import asyncio
from dataclasses import asdict
import numpy as np
import pytest

from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
    SemanticMergeItem, SemanticSimilarityMergePolicy, merge_semantically_async,
    _qualified_pairs, _complete_link_clusters, _signature_bytes,
)


@pytest.mark.parametrize('seed',[1,2,3,4])
def test_disk_pairs_and_complete_link_equal_dense_memory_path(tmp_path,seed):
    rng=np.random.default_rng(seed)
    vectors=rng.normal(loc=3.,scale=.5,size=(24,12)).astype(np.float32)
    vectors/=np.linalg.norm(vectors,axis=1)[:,None]
    items=[SemanticMergeItem(f'label-{i:03d}','label') for i in range(len(vectors))]
    original=_qualified_pairs(vectors,threshold=.90,block_size=5)
    spilled=_qualified_pairs(vectors,threshold=.90,block_size=5,workspace_dir=tmp_path)
    try:
        assert list(spilled.items())==list(original.items())
        assert _complete_link_clusters(items,spilled,threshold=.90)==_complete_link_clusters(items,original,threshold=.90)
    finally:spilled.close()


def test_tie_order_includes_tuple_and_string_prefixes():
    signatures=[('a',),('a','b'),('aa',),('a','aa'),('','b'),('a\x00',),('a\x01',),('é',)]
    assert sorted(signatures,key=_signature_bytes)==sorted(signatures)


def test_memmap_embedding_path_has_identical_result_without_concatenate(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as module
    items=[SemanticMergeItem(f'i{i:03d}',str(i)) for i in range(30)]
    def embedding(labels):return [[1.,0.,0.] if int(label)<15 else [0.,1.,0.] for label in labels]
    policy=SemanticSimilarityMergePolicy(batch_size=7,dimension=3)
    options={'semantic_embedding_callable':embedding}
    original=asyncio.run(merge_semantically_async(items,stage_key='dense',options=options,policy=policy))
    def refuse(*args,**kwargs):raise AssertionError('full vector concatenate')
    monkeypatch.setattr(module.np,'concatenate',refuse)
    spilled=asyncio.run(merge_semantically_async(items,stage_key='dense',options={**options,'semantic_workspace_dir':tmp_path},policy=policy))
    assert asdict(spilled)==asdict(original)
    assert not list(tmp_path.rglob('vectors.dat'))
    assert not list(tmp_path.rglob('pairs.sqlite3'))


def test_semantic_preflight_refuses_before_provider_or_memmap(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as module
    monkeypatch.setattr(module.shutil,'disk_usage',lambda path:SimpleNamespace(free=0))
    def refuse(labels):raise AssertionError('provider called before disk preflight')
    with pytest.raises(module.SemanticMergeError,match='Free disk space and resume') as error:
        asyncio.run(merge_semantically_async([SemanticMergeItem('a','A'),SemanticMergeItem('b','B')],stage_key='capacity',
            options={'semantic_workspace_dir':tmp_path,'semantic_embedding_callable':refuse},policy=SemanticSimilarityMergePolicy(dimension=3)))
    assert error.value.reason_code=='semantic_workspace_capacity'
    assert not list(tmp_path.rglob('vectors.dat'))


def test_pair_growth_capacity_failure_removes_scratch(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as module
    def refuse(*args,**kwargs):raise module.SemanticMergeError('disk capacity',reason_code='semantic_workspace_capacity')
    monkeypatch.setattr(module,'_require_semantic_disk_space',refuse)
    with pytest.raises(module.SemanticMergeError,match='disk capacity'):
        _qualified_pairs(np.eye(3,dtype=np.float32),threshold=.9,block_size=2,workspace_dir=tmp_path)
    assert not list(tmp_path.rglob('pairs.sqlite3'))


def test_clustering_failure_removes_vector_and_pair_scratch(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as module
    calls = []
    def embed(labels):
        calls.append(tuple(labels))
        return [[1., 0., 0.] for _ in labels]
    def fail(*args, **kwargs):
        raise OSError(28, 'No space left on device')
    def run():
        return asyncio.run(merge_semantically_async(
            [SemanticMergeItem('a', 'A'), SemanticMergeItem('b', 'B')],
            stage_key='capacity', checkpoint_dir=tmp_path / 'checkpoints',
            options={'semantic_workspace_dir': tmp_path, 'semantic_embedding_callable': embed},
            policy=SemanticSimilarityMergePolicy(dimension=3),
        ))
    with monkeypatch.context() as patch:
        patch.setattr(module, '_complete_link_clusters', fail)
        with pytest.raises(module.SemanticMergeError,match='resume from validated embedding checkpoints') as error:
            run()
    assert error.value.reason_code=='semantic_workspace_storage'
    assert not list(tmp_path.rglob('vectors.dat'))
    assert not list(tmp_path.rglob('pairs.sqlite3'))
    assert calls
    calls.clear()
    assert run().clusters[0].member_ids == ('a', 'b')
    assert not calls


def test_disk_centroid_order_matches_memory_across_blocks(tmp_path):
    from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
        SemanticMergeCluster, _semantic_cluster_order,
    )
    vectors = np.random.default_rng(81).normal(size=(80, 14000)).astype(np.float32)
    disk = np.memmap(tmp_path / "vectors", dtype=np.float32, mode="w+", shape=vectors.shape)
    try:
        disk[:] = vectors
        items = [SemanticMergeItem(str(i), str(i)) for i in range(len(disk))]
        groups = [[str(i) for i in range(40)]] + [[str(i)] for i in range(40, 80)]
        clusters = tuple(SemanticMergeCluster(tuple(ids), 1.) for ids in groups)
        expected = _semantic_cluster_order(items, clusters, vectors, power_iterations=2)
        assert expected != clusters
        assert _semantic_cluster_order(items, clusters, disk, power_iterations=2) == expected
    finally:
        disk._mmap.close()


@pytest.mark.parametrize("reason", ["semantic_workspace_capacity", "semantic_workspace_storage"])
def test_legacy_scratch_failure_allows_continuation(reason):
    from reflection_engine.Reflection_engine_main.reflection_continuation import assess_continuation
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionRecord
    record = ReflectionExecutionRecord("job", None, {
        "status": "failed", "failure_recoverable": False, "failure_code": "consolidation_nonconvergent",
        "failure_detail": reason + ";provider_calls=2",
    })
    assert record.recoverable
    assessment = assess_continuation(record)
    assert assessment.allowed and "disk" in assessment.message
