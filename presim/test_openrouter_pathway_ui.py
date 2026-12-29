"""Exercise the actual Pathway Builder embedding controls against an isolated project."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_hosted_model_selection_and_embedding_controls(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.retrieval import openrouter_embeddings as embeddings

    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects"))
    monkeypatch.setattr(embeddings, "OPENROUTER_CONFIG_PATH", tmp_path / "openrouter.json")
    ui = Path(__file__).parent / "pre_simulation/pathway_builder/memory_pathway_ui.py"
    page = AppTest.from_file(str(ui), default_timeout=30).run()
    assert not page.exception
    backend = page.selectbox(key="pathway_embedding_backend")
    assert (backend.label, backend.options, backend.value) == ("Embedding backend", ["OpenRouter", "Local"], "openrouter")
    selector = page.selectbox(key="algo2_bi_encoder_model_name_openrouter")
    assert selector.label == "Embedding model" and "OpenAI · Text Embedding 3 Large" in selector.options
    assert selector.value == embeddings.OPENROUTER_EMBEDDING_MODEL
    selector.select(embeddings.OPENROUTER_OPENAI_EMBEDDING_MODEL).run()
    assert not page.exception
    batch = page.number_input(key="algo2_openai_embedding_batch_size")
    parallel = page.number_input(key="algo2_openai_parallel_requests")
    assert (batch.label, batch.value, batch.min, batch.max) == ("Maximum texts per request", 400, 1, 512)
    assert (parallel.label, parallel.value, parallel.min, parallel.max) == ("Parallel requests", 12, 1, 16)
    assert any(
        [getattr(column.children.get(0), "key", None) for column in row.children.values() if column.type == "column"]
        == [batch.key, parallel.key]
        for row in batch.root if hasattr(row, "children")
    )
    assert not any("dimension" in widget.label.lower() for widget in page.number_input)
    assert {"Attention method", "Processing device"}.isdisjoint(widget.label for widget in page.selectbox)
    assert "Embedding prompt preset" not in {widget.label for widget in page.text_input}

    batch.set_value(512).run()
    page.number_input(key="algo2_openai_parallel_requests").set_value(16).run()
    assert page.number_input(key="algo2_openai_embedding_batch_size").value == 512
    assert page.number_input(key="algo2_openai_parallel_requests").value == 16
    assert not page.exception

    page.selectbox(key="pathway_embedding_backend").select("local").run()
    assert not page.exception
    assert page.text_input(key="algo2_bi_encoder_model_name").value == "Qwen/Qwen3-Embedding-4B"
    assert page.selectbox(key="algo2_encoder_device").label == "Processing device"
    assert not any("dimension" in widget.label.lower() for widget in page.number_input)


def test_legacy_backend_toggle_migrates_to_dropdown(tmp_path, monkeypatch):
    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects"))
    ui = Path(__file__).parent / "pre_simulation/pathway_builder/memory_pathway_ui.py"
    page = AppTest.from_file(str(ui), default_timeout=30)
    page.session_state["shared_qwen_use_openrouter"] = False
    page.run()
    assert not page.exception and page.selectbox(key="pathway_embedding_backend").value == "local"
    page.selectbox(key="pathway_embedding_backend").select("openrouter").run()
    assert not page.exception and page.selectbox(key="pathway_embedding_backend").value == "openrouter"
