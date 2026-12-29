"""Pre-Simulation tests must inject provider responses and use temporary projects."""

import httpx
import pytest
import requests


@pytest.fixture(autouse=True)
def isolate_presimulation_tests(monkeypatch, tmp_path):
    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "default-projects"))

    def block_network(*args, **kwargs):
        raise AssertionError(
            "Pre-Simulation tests must use a fake HTTP transport. "
            "Ensure the installer first cached the tiktoken dictionaries."
        )

    async def block_async_network(*args, **kwargs):
        block_network()

    monkeypatch.setattr(requests.sessions.Session, "request", block_network)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block_async_network)
