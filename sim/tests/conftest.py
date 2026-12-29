"""Keep Simulation test settings separate from local providers."""
import pytest


@pytest.fixture(autouse=True)
def isolated_provider_files(tmp_path, monkeypatch):
    from simulation_engine.llm import llm_config_panel_sim_engine as engine
    from simulation_engine.llm.llm_router_sim_engine import SimulationEngineLLMRouter
    from simulation_engine.sub_agents import pathway_retrieval

    folder = tmp_path / "local-provider-config"
    folder.mkdir()
    monkeypatch.setattr(engine, "CONFIG_DIR", folder)
    monkeypatch.setattr(SimulationEngineLLMRouter, "DEFAULT_CONFIG_DIR", folder)
    monkeypatch.setattr(pathway_retrieval, "_OPENROUTER_CONFIG_PATH", folder / "openrouter.json")
