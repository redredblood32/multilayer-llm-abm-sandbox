"""Read-only recovery plans. A plan digest is an approval, never a credential."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from .accepted_atomic_reuse import prepare_reuse
from .reflection_execution_store import (ReflectionExecutionStore,
    ReflectionExecutionIncompatible, canonical_sha256)
from .processing.semantic_similarity_merge import hosted_binding


def child_id(record):
    return "analysis_" + canonical_sha256(["embedding-rebuild.v1", record.run_id,
                                           record.payload["checkpoint_sequence"]])[:32]


def approval(record, marker):
    return canonical_sha256([record.payload, marker, child_id(record), hosted_binding()])


@lru_cache(maxsize=16)
def preview(base, run_id, sequence):
    store = ReflectionExecutionStore(base)
    loaded = store.load_frozen_input(run_id)
    record = loaded["record"]
    frozen, uploaded = loaded["frozen"], loaded["uploaded"]
    configuration = frozen["llm_configuration"]
    if (record.payload["checkpoint_sequence"] != sequence or "embedding" in frozen
            or configuration.get("consolidation", configuration).get("provider") != "openrouter"):
        raise ReflectionExecutionIncompatible("Saved settings changed.")
    with prepare_reuse(store, run_id, uploaded["source_uploaded_json"], uploaded["execution_json"],
                       configuration, complete=True) as (marker, _):
        return approval(record, marker), marker["accepted_item_count"]


def check_access():
    from .processing.semantic_similarity_merge import _provider_config, REFLECTION_PROVIDER_CONFIG_DIR
    try:
        key = _provider_config(REFLECTION_PROVIDER_CONFIG_DIR, "openrouter").get("apikey")
    except RuntimeError:
        key = None
    if not str(key or "").strip():
        raise ReflectionExecutionIncompatible("Check OpenRouter access before continuing.")


# Verification can scan gigabytes. Streamlit polls only the existing card.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reflection-preview")


@lru_cache(maxsize=16)
def preview_job_for(base, run_id, sequence):
    return _pool.submit(preview, base, run_id, sequence)


def invalidate_preview():
    preview.cache_clear()
    preview_job_for.cache_clear()
