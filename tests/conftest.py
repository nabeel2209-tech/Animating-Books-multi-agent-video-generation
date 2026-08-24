"""Test isolation.

The suite must not care whether Ollama or ComfyUI happen to be running.
Without this, `Studio` resolves a live model by default and the refinement
passes fire during unrelated tests -- which turns a 25-second suite into a
several-minute one, and makes results depend on which model is pulled.

Tests that want a model inject a stub explicitly.
"""

import pytest


@pytest.fixture(autouse=True)
def no_live_model(monkeypatch):
    def refuse(*args, **kwargs):
        return None, "local model disabled in tests"

    monkeypatch.setattr("bookreel.run.studio.resolve_llm", refuse)
    monkeypatch.setattr("bookreel.providers.ollama.resolve_llm", refuse, raising=False)

    def refuse_image(*args, **kwargs):
        return None, "local image engine disabled in tests"

    monkeypatch.setattr("bookreel.run.studio.resolve_image_backend", refuse_image)
