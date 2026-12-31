"""Model provider plugin registry + streaming RAG integration."""
from __future__ import annotations

import numpy as np
import pytest

from pagex.core import rag
from pagex.core.config import CFG
from pagex.core.models import GenResult
from pagex.core.providers import (ProviderError, available_providers,
                                  get_provider, register_provider,
                                  unregister_provider)
from pagex.core.store import Chunk, Store


class _FakeProvider:
    name = "fake"
    label = "Fake provider"

    def __init__(self):
        self.instances = 0
        self.stream_calls = 0

    def embed(self, texts):
        out = []
        for _ in texts:
            v = np.zeros(8, dtype=np.float32)
            v[0] = 1.0
            out.append(v.tolist())
        return out

    def generate(self, prompt, *, max_tokens=None, temperature=0.2, stop=None):
        return GenResult(text="generated", tokens=1, seconds=0.01, tok_per_s=100.0)

    def stream(self, prompt, *, max_tokens=None, temperature=0.2, stop=None,
               on_result=None):
        self.stream_calls += 1
        for piece in ("Angular momentum ", "is conserved ",
                      "[doc:Physics p.1]."):
            yield piece
        if on_result is not None:
            on_result(GenResult(text="Angular momentum is conserved [doc:Physics p.1].",
                                tokens=3, seconds=0.02, tok_per_s=150.0))

    def vision(self, image, prompt, *, max_tokens=None, temperature=0.0):
        return GenResult(text="{}", tokens=1, seconds=0.0, tok_per_s=0.0)

    def status(self):
        return {"state": "fake-loaded"}


def _seed_store(tmp_path) -> Store:
    store = Store(tmp_path / "prov.db")
    store.put_document("d1", "Physics", "/tmp/phys.png", "image", 1, "ready")
    store.put_page("p1", "d1", 1, None, 1000, 1400)
    store.put_blocks([{
        "block_id": "b1", "page_id": "p1", "doc_id": "d1", "seq": 0,
        "kind": "paragraph", "bbox": [0, 0, 100, 100],
        "text": "Angular momentum is conserved when no external torque acts.",
        "latex": "",
    }])
    store.put_chunks([Chunk(
        chunk_id="c1", doc_id="d1", page_id="p1", block_ids=["b1"],
        content="Angular momentum is conserved when no external torque acts.",
        visual_desc="", vec=None, vec_dim=0, token_count=12)])
    return store


def test_builtin_provider_registered():
    providers = available_providers()
    assert "llama_cpp" in providers
    assert "llama" in providers["llama_cpp"].lower()
    assert get_provider("llama_cpp").name == "llama_cpp"


def test_register_instance_and_select_via_config(monkeypatch):
    fake = _FakeProvider()
    register_provider("fake_unit", fake)
    try:
        assert available_providers()["fake_unit"] == "Fake provider"
        assert get_provider("fake_unit") is fake
        monkeypatch.setattr(CFG, "provider", "fake_unit")
        assert get_provider() is fake
    finally:
        unregister_provider("fake_unit")


def test_register_factory_is_cached_and_validated():
    created = []

    class FactoryProvider(_FakeProvider):
        label = "Factory provider"

        def __init__(self):
            super().__init__()
            created.append(1)

    unregister_provider("factory_unit")
    register_provider("factory_unit", FactoryProvider)
    try:
        first = get_provider("factory_unit")
        second = get_provider("factory_unit")
        assert first is second
        assert len(created) == 1
    finally:
        unregister_provider("factory_unit")


def test_unknown_provider_error_lists_available():
    with pytest.raises(ProviderError) as err:
        get_provider("does_not_exist")
    assert "unknown model provider" in str(err)
    assert "llama_cpp" in str(err)


def test_duplicate_registration_respects_replace_flag():
    a, b = _FakeProvider(), _FakeProvider()
    register_provider("dup_unit", a)
    try:
        with pytest.raises(ProviderError):
            register_provider("dup_unit", b, replace=False)
        assert get_provider("dup_unit") is a
    finally:
        unregister_provider("dup_unit")


def test_rag_streams_tokens_stages_and_uses_provider(tmp_path):
    store = _seed_store(tmp_path)
    provider = _FakeProvider()
    tokens: list[str] = []
    stages: list[str] = []
    try:
        result = rag.answer_query(
            store, "angular momentum", provider=provider,
            embedder=provider.embed, on_token=tokens.append,
            progress=stages.append, persist=False)
        assert provider.stream_calls == 1
        assert "".join(tokens) == result.answer
        assert "Angular momentum is conserved" in result.answer
        assert result.citations
        assert result.grounded is True
        # generator final stats were captured via on_result
        assert result.gen is not None and result.gen.tokens == 3
        assert stages[0] == "searching"
        assert "generating" in stages and stages[-1] == "done"
    finally:
        store.close_all()
