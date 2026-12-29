"""Offline regression tests for the saved HTTP 400 and physical request journal."""
import asyncio
import json
import sqlite3
from pathlib import Path

import httpx
import numpy as np
import pytest

from reflection_engine.Reflection_engine_main import embedding_recovery as recovery
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import AsyncRequestLimiter
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import provider_http_error
from reflection_engine.Reflection_engine_main.llm.provider_recovery import ProviderPaused
from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as sem
from reflection_engine.Reflection_engine_main.processing.embedding_ranges import embed_ranges
from reflection_engine.Reflection_engine_main.reflection_continuation import assess_continuation
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionIncompatible, durable_json_replace)
from reflection_engine.tests.test_accepted_atomic_reuse import fixture, AtomicSignalLabeler, _atomic_item_input_sha256


def reject(status=400, message="unspecified"):
    return provider_http_error("openrouter", httpx.Response(status, json={"error":{"message":message}}))


def vectors(labels):
    return [[k+1, 1] for k in labels]


def run(tmp_path, provider, size=400, batch=0, **kwargs):
    return asyncio.run(embed_ranges(tmp_path/"requests.db", identity="stage", batch=batch,
        labels=list(range(size)), policy=sem.SemanticSimilarityMergePolicy(dimension=2),
        limiter=AsyncRequestLimiter(1), validate=sem._validated_vectors, invoke=provider, **kwargs))


@pytest.mark.parametrize("size", [400, 305])
def test_only_failed_ranges_split_and_republication_is_local(tmp_path, size):
    calls = []
    async def provider(labels):
        calls.append((labels[0], len(labels)))
        if len(labels) == size or (labels[0] and len(labels)>100):
            raise reject()
        return vectors(labels)
    result, n, total = run(tmp_path, provider, size)
    mid = (size+1)//2
    assert calls == [(0,size),(0,size),(0,mid),(mid,size-mid),
                     (mid,(size-mid)//2),(mid+(size-mid)//2,(size-mid)//2)]
    assert n == total == 6
    expected = sem._validated_vectors(vectors(range(size)), expected_count=size, dimension=2)
    np.testing.assert_array_equal(result, expected)
    rebuilt, n, total = run(tmp_path, provider, size)
    assert n == 0 and total == len(calls) == 6
    np.testing.assert_array_equal(rebuilt, expected)


def test_interruption_after_first_half_requires_explicit_decision(tmp_path):
    calls = []
    class Crash(BaseException): pass
    async def provider(labels):
        calls.append((labels[0],len(labels)))
        if len(labels)==400:
            raise reject()
        if len(calls)==4:
            raise Crash
        return vectors(labels)
    with pytest.raises(Crash):
        run(tmp_path, provider)
    with pytest.raises(ProviderPaused) as caught:
        run(tmp_path, provider)
    assert caught.value.failure.code == "embedding_uncertain" and len(calls)==4
    result,n,_ = run(tmp_path, provider, approve_uncertain=True)
    assert n == 1 and calls[-1] == (200,200)
    np.testing.assert_array_equal(result, sem._validated_vectors(vectors(range(400)),expected_count=400,dimension=2))
    with sqlite3.connect(tmp_path/"requests.db") as db:
        db.execute("UPDATE requests SET digest='bad' WHERE state='accepted'")
    with pytest.raises(ProviderPaused) as caught:
        run(tmp_path, provider)
    assert caught.value.failure.code == "semantic_embedding_checkpoint_corrupt" and len(calls)==5


def test_full_split_uses_exact_global_allowance(tmp_path):
    calls=[]
    async def provider(labels):
        calls.append(len(labels))
        if len(labels)>25: raise reject()
        return vectors(labels)
    assert run(tmp_path,provider)[1] == 32
    assert calls.count(25) == 16
    for _ in range(2):
        with pytest.raises(ProviderPaused) as caught:
            run(tmp_path,provider,batch=1)
        assert caught.value.failure.code == "embedding_budget"
        assert len(calls)==33
    assert run(tmp_path,provider,batch=1,renewal=1)[1] == 31


@pytest.mark.parametrize("status,message,code,size",[
    (400,"invalid model sk-private","provider_request_invalid",400),
    (401,"denied","provider_access_denied",400),(402,"credits","provider_credit_limit",400),
    (403,"denied","provider_access_denied",400),(400,"other","embedding_minimum",25)])
def test_no_split_on_configuration_access_or_minimum(tmp_path,status,message,code,size):
    async def provider(labels): raise reject(status,message)
    with pytest.raises(ProviderPaused) as caught:
        run(tmp_path,provider,size)
    failure = caught.value.failure
    assert failure.code == code and failure.actual_provider_calls == 1
    assert b"sk-private" not in (tmp_path/"requests.db").read_bytes()


def test_retries_charge_allowance(tmp_path,monkeypatch):
    async def no_sleep(*args): pass
    monkeypatch.setattr(asyncio,"sleep",no_sleep)
    async def provider(labels):raise reject(429)
    with pytest.raises(ProviderPaused) as caught:
        run(tmp_path,provider,limit=1)
    assert caught.value.failure.code=="embedding_budget"
    assert caught.value.failure.actual_provider_calls==2


def legacy(tmp_path,monkeypatch):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    store=api.execution_store
    cp=store.checkpoint_session("donor")
    for unit,step in items[2:]:
        text=AtomicSignalLabeler._context(unit,step)["segment_text"]
        atom=dict(text=text,source_start=0,source_end=len(text),local_label="durable signal",
                  semantic_label="mixed",atomic_note="Durable test signal.",confidence="high")
        cp.save_work("atomic_items",step.chain_step_id,_atomic_item_input_sha256(unit,step),
                     {"atoms":[atom],"attempts":[{"ok":True,"attempt_index":1,"chain_step_id":step.chain_step_id}]})
    frozen=store.load_frozen_input("donor")["frozen"]
    frozen.pop("embedding")
    durable_json_replace(store._input_path("donor"),frozen)
    root=store.run_dir("donor")/"dataset_measurement/hierarchy/a/_semantic_embedding/stage/hash"
    root.mkdir(parents=True)
    for i in range(6): np.save(root/f"batch-{i:06d}.npy",np.ones((1,4096)))
    record=store._change("donor",status="failed",phase="consolidation",failure_code="provider_request_invalid",
        failure_detail="provider_status=400;provider_calls=0",failure_recoverable=False,
        progress_context={"provider":"openrouter","run_id":"donor"})
    return api,record,items


def test_legacy_approval_is_linked_and_idempotent(tmp_path,monkeypatch):
    api,record,items=legacy(tmp_path,monkeypatch)
    store=api.execution_store
    assert assess_continuation(record).action=="rebuild"
    seq=record.payload["checkpoint_sequence"]
    token,count=recovery.preview(store.base_dir,"donor",seq)
    assert count==len(items)
    with pytest.raises(ReflectionExecutionIncompatible):
        api.continue_execution("donor",expected_sequence=seq,recovery_token="bad")
    assert not store.run_dir(recovery.child_id(record)).exists()
    with pytest.raises(ReflectionExecutionIncompatible):
        api.continue_execution("donor",expected_sequence=seq-1,recovery_token=token)
    handle=api.continue_execution("donor",expected_sequence=seq,recovery_token=token)
    assert handle==api.continue_execution("donor",expected_sequence=seq,recovery_token=token)
    new=store.load_frozen_input(handle.execution_id)
    assert new["frozen"]["embedding"]==sem.hosted_binding()
    assert new["frozen"]["accepted_atomic_source"]["accepted_item_count"]==len(items)
    assert not list(new["record"].run_dir.rglob("*.npy"))
    assert store.load("donor")==record
    assert len(list(record.run_dir.rglob("*.npy")))==6


def test_missing_step_cannot_fall_back_to_paid_labelling(tmp_path,monkeypatch):
    api,record,_=legacy(tmp_path,monkeypatch)
    seq=record.payload["checkpoint_sequence"]
    token,_=recovery.preview(api.base_dir,"donor",seq)
    next((record.run_dir/"measurement_execution/atomic_items").glob("*.json")).unlink()
    with pytest.raises(ReflectionExecutionIncompatible,match="missing"):
        api.continue_execution("donor",expected_sequence=seq,recovery_token=token)
    assert api.latest_attempt(recovery.child_id(record)) is None


@pytest.mark.parametrize("problem", ["model","wrong_namespace","missing","duplicate","nan","zero","width","valid","native_name"])
def test_hosted_wire_format_and_vector_validation(tmp_path,problem):
    from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import default_reflection_llm_configuration
    model = sem.OPENAI_POLICY.openrouter_model
    def handler(request):
        payload=json.loads(request.content)
        assert payload == {"input":["A","B"],"encoding_format":"float","model":model}
        a,b=[1.]+[0.]*3071,[0.,1.]+[0.]*3070
        if problem=="nan": a[0]="NaN"
        if problem=="zero": a[0]=0
        if problem=="width": a.pop()
        data=[{"index":1,"embedding":b},{"index":0,"embedding":a}]
        if problem=="duplicate": data[0]["index"]=0
        if problem=="missing": data.pop()
        returned_model = {
            "model": "text-embedding-3-small",
            "wrong_namespace": "other/text-embedding-3-large",
            "native_name": "text-embedding-3-large",
        }.get(problem, model)
        return httpx.Response(200,json={"model":returned_model,"data":data})
    async def invoke():
        async with sem.AsyncQwenEmbeddingSession(
                {"_embedding_binding":sem.hosted_binding(),"llm_configuration":default_reflection_llm_configuration()},
                transport=httpx.MockTransport(handler)) as session:
            return sem._validated_vectors(await session.embed_batch(["A","B"]),expected_count=2,dimension=3072)
    if problem in {"valid", "native_name"}:
        np.testing.assert_array_equal(asyncio.run(invoke())[:,:2],np.eye(2))
    else:
        with pytest.raises(sem.SemanticEmbeddingResponseInvalid):asyncio.run(invoke())


def test_missing_credentials_block_link_before_staging(tmp_path,monkeypatch):
    api,record,_=legacy(tmp_path,monkeypatch)
    seq=record.payload["checkpoint_sequence"]
    token,_=recovery.preview(api.base_dir,"donor",seq)
    monkeypatch.setattr(sem,"REFLECTION_PROVIDER_CONFIG_DIR",tmp_path/"missing")
    with pytest.raises(ReflectionExecutionIncompatible,match="access"):
        api.continue_execution("donor",expected_sequence=seq,recovery_token=token)
    assert not api.execution_store.run_dir(recovery.child_id(record)).exists()


def test_linked_worker_publishes_and_reopens_with_zero_labelling(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main import dataset_measurement as dataset, reflection_measurement as core
    from reflection_engine.Reflection_engine_main.dataset_reporting import prepare_dataset_report, reopen_dataset_report
    from reflection_engine.Reflection_engine_main.headless_worker.runner import run_reflection_attempt
    from reflection_engine.tests.test_reflection_execution_resume import _highlevel
    api, record, items = legacy(tmp_path, monkeypatch)
    seq = record.payload["checkpoint_sequence"]
    token, _ = recovery.preview(api.base_dir, "donor", seq)
    handle = api.continue_execution("donor", expected_sequence=seq, recovery_token=token)
    worker = api.registry.attempt_store(handle.execution_id, handle.attempt_id)
    requests = []

    def no_labelling(*args, **kwargs):
        pytest.fail("A strict recovery must never dispatch a labelling request")

    async def fake_post(self, url, *, headers, payload):
        requests.append(payload["model"])
        return {"model": "text-embedding-3-large", "data": [
            {"index":i, "embedding":[0.]*i + [1.] + [0.]*(3071-i)}
            for i in range(len(payload["input"]))]}

    original = dataset.run_dataset_measurement
    def measure(ref, **kwargs):
        kwargs["llm_options"]["hierarchical_llm"] = _highlevel
        return original(ref, **kwargs)

    monkeypatch.setattr(dataset, "run_dataset_measurement", measure)
    monkeypatch.setattr(AtomicSignalLabeler, "label_batch", no_labelling)
    monkeypatch.setattr(sem.AsyncQwenEmbeddingSession, "_post", fake_post)
    run_reflection_attempt(worker)
    assert worker.read_state().status == "completed", worker.read_state().error
    assert requests and set(requests) == {"openai/text-embedding-3-large"}
    draft = api.run_store.load_measurement_draft(handle.execution_id)
    for scope in draft.measurement["agent_types"]:
        dataset.build_dataset_cohorts(draft.measurement, agent_type=scope["agent_type"],
            configuration={"run_id":draft.measurement["run_id"], "agent_type":scope["agent_type"],
                "context_controls":dict(core.DEFAULT_CONTEXT_CONTROLS),"controlled_highlevel_ids":[]},
            output_dir=draft.run_dir/"dataset_cohorts")
    report = prepare_dataset_report(draft)
    reopened = reopen_dataset_report(draft)
    accounting = reopened.manifest["atomic_reuse_accounting"]
    assert accounting == report.manifest["atomic_reuse_accounting"]
    assert accounting["accepted_atomic_items_reused"] == len(items)
    assert accounting["new_recorded_atomic_provider_attempts"] == 0
    assert api.execution_store.load("donor") == record


def test_simultaneous_approvals_launch_a_single_worker(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import Mock
    from reflection_engine.Reflection_engine_main.headless_worker import api as worker_api
    api, record, _ = legacy(tmp_path, monkeypatch)
    seq = record.payload["checkpoint_sequence"]
    token, _ = recovery.preview(api.base_dir, "donor", seq)
    launch = Mock(wraps=worker_api.launch_reflection_worker)
    monkeypatch.setattr(worker_api, "launch_reflection_worker", launch)
    ready = Barrier(2)
    def submit():
        ready.wait(timeout=10)
        return api.continue_execution("donor", expected_sequence=seq, recovery_token=token)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(submit) for _ in range(2)]
        assert first.result() == second.result()
    assert launch.call_count == 1


def test_recovery_policy_tampering_is_detected_at_reopen(tmp_path, monkeypatch):
    api, record, _ = legacy(tmp_path, monkeypatch)
    seq = record.payload["checkpoint_sequence"]
    token, _ = recovery.preview(api.base_dir, "donor", seq)
    linked = api.continue_execution("donor", expected_sequence=seq, recovery_token=token)
    store = api.execution_store
    frozen = store.load_frozen_input(linked.execution_id)["frozen"]
    frozen["embedding"]["policy"]["openrouter_model"] = "other-model-same-dimension"
    durable_json_replace(store._input_path(linked.execution_id), frozen)
    with pytest.raises(ReflectionExecutionIncompatible, match="embedding"):
        store.load_frozen_input(linked.execution_id)
