"""Tests must never discover or reconcile a user's live Reflection store."""
from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def isolated_reflection_defaults(monkeypatch, tmp_path, tmp_path_factory):
    from reflection_engine.Reflection_engine_main.dataset_measurement import clear_verified_measurements
    from reflection_engine.Reflection_engine_main.dataset_reporting import clear_verified_reports
    clear_verified_measurements()
    clear_verified_reports()
    from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionStore
    from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
    from reflection_engine.Reflection_engine_main.llm import llm_router_reflection as router
    from reflection_engine.Reflection_engine_main.processing import semantic_similarity_merge as semantic
    from reflection_engine.Reflection_engine_main import llm_client

    live = Path(__file__).resolve().parents[1] / 'Reflection_result'
    for cls in (ReflectionRunStore, ReflectionExecutionStore):
        original = cls.__init__
        def isolated(self, base_dir=None, _original=original, **kwargs):
            target = Path(base_dir) if base_dir is not None else tmp_path / 'results'
            if target.resolve() == live.resolve() or live.resolve() in target.resolve().parents:
                raise AssertionError('Tests may not access the live Reflection store')
            _original(self, target, **kwargs)
        monkeypatch.setattr(cls, '__init__', isolated)
    provider_dir = tmp_path_factory.mktemp('reflection-providers')
    (provider_dir / 'openrouter.json').write_text('{"apikey":"fixture-key"}')
    (provider_dir / 'ollama.json').write_text('{"host":"http://127.0.0.1:11434"}')
    monkeypatch.setattr(panel, 'CONFIG_DIR', provider_dir)
    monkeypatch.setattr(router, 'REFLECTION_PROVIDER_CONFIG_DIR', provider_dir)
    monkeypatch.setattr(semantic, 'REFLECTION_PROVIDER_CONFIG_DIR', provider_dir)
    monkeypatch.setattr(llm_client, 'DEFAULT_CONFIG_PATH', tmp_path / 'llm.json')

    monkeypatch.setattr(router.ReflectionLLMRouter, 'DEFAULT_CONFIG_DIR', provider_dir)
    # Fakes/MockTransport remain usable; an accidentally unmocked request fails closed.
    import requests
    import httpx
    def no_network(*args, **kwargs):
        raise AssertionError('Reflection tests must inject a provider transport')
    async def no_async_network(*args, **kwargs):
        raise AssertionError('Reflection tests must inject a provider transport')
    monkeypatch.setattr(requests.sessions.Session, 'request', no_network)
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', no_async_network)
