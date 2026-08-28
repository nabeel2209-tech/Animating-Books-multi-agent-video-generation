"""Test isolation.

The suite must not care whether Ollama, ComfyUI or a face model are present on
the machine. Without this, `Studio` resolves whichever live backend happens to
be running: results stop being deterministic, and a test that should take a
second spends twenty of them doing real diffusion.

This is deliberately **session-scoped**. An autouse `monkeypatch` fixture is
function-scoped and therefore cannot apply during the setup of a module- or
session-scoped fixture, which is exactly where an expensive pipeline fixture
lives. That gap let the editor tests reach a running ComfyUI and generate real
frames. Patching for the whole session closes it.

Tests that want a backend inject a stub explicitly.
"""

from unittest import mock

import pytest


@pytest.fixture(scope="session", autouse=True)
def no_live_backends():
    def refuse(reason):
        return lambda *args, **kwargs: (None, reason)

    patches = [
        mock.patch("bookreel.run.studio.resolve_llm",
                   refuse("local model disabled in tests")),
        mock.patch("bookreel.run.studio.resolve_image_backend",
                   refuse("local image engine disabled in tests")),
        mock.patch("bookreel.run.studio.resolve_face_embedder",
                   refuse("face model disabled in tests")),
        mock.patch("bookreel.run.studio.resolve_speech",
                   refuse("speech model disabled in tests")),
    ]
    for patch in patches:
        patch.start()
    yield
    for patch in patches:
        patch.stop()
