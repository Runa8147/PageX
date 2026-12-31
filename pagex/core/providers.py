"""Swappable model providers (plugin registry).

Every AI capability the app needs is expressed through three small methods:

* ``embed(texts)``           - text -> vectors
* ``generate(prompt, ...)``  - text/messages -> GenResult
* ``stream(prompt, ...)``    - incremental tokens for responsive chat
* ``vision(image, prompt)``  - page image -> structured JSON text

The default implementation is :class:`LlamaCppProvider` (local GGUF models).
New backends (a different runtime, a test double, a future ONNX build) can be
registered from outside without touching the pipeline, RAG or GUI::

    from pagex.core.providers import register_provider
    register_provider("my_backend", MyProvider)

and selected in ``pagex.toml`` with ``[models] provider = "my_backend"``.
"""
from __future__ import annotations

import logging
from typing import Callable, Iterator, Protocol, Sequence, runtime_checkable

from .config import CFG
from .models import GenResult

log = logging.getLogger(__name__)


@runtime_checkable
class ModelProvider(Protocol):
    """The contract a model backend must satisfy."""

    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def generate(self, prompt, *, max_tokens: int | None = None,
                 temperature: float = 0.2,
                 stop: Sequence[str] | None = None) -> GenResult: ...

    def stream(self, prompt, *, max_tokens: int | None = None,
               temperature: float = 0.2, stop: Sequence[str] | None = None,
               on_result: Callable[[GenResult], None] | None = None) -> Iterator[str]: ...

    def vision(self, image, prompt: str, *, max_tokens: int | None = None,
               temperature: float = 0.0) -> GenResult: ...

    def status(self) -> dict: ...


class LlamaCppProvider:
    """Built-in local backend backed by llama-cpp-python GGUF models."""

    name = "llama_cpp"
    label = "llama.cpp (GGUF, built-in)"
    description = "Local GGUF models on CPU via llama-cpp-python"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from . import models
        return models.embed_texts(texts)

    def generate(self, prompt, *, max_tokens: int | None = None,
                 temperature: float = 0.2,
                 stop: Sequence[str] | None = None) -> GenResult:
        from . import models
        return models.generate(prompt, max_tokens=max_tokens,
                               temperature=temperature, stop=stop)

    def stream(self, prompt, *, max_tokens: int | None = None,
               temperature: float = 0.2, stop: Sequence[str] | None = None,
               on_result: Callable[[GenResult], None] | None = None
               ) -> Iterator[str]:
        from . import models
        yield from models.stream_messages(
            prompt, max_tokens=max_tokens, temperature=temperature,
            stop=stop, on_result=on_result)

    def vision(self, image, prompt: str, *, max_tokens: int | None = None,
               temperature: float = 0.0) -> GenResult:
        from . import models
        return models.vision_generate(image, prompt, max_tokens=max_tokens,
                                      temperature=temperature)

    def status(self) -> dict:
        from . import models
        return models.model_report()


class ProviderError(ValueError):
    """Raised when a provider name is not registered."""


_PROVIDERS: dict[str, ModelProvider] = {}
_FACTORIES: dict[str, Callable[[], ModelProvider]] = {}


def register_provider(name: str, provider: ModelProvider | type | Callable[[], ModelProvider],
                      *, replace: bool = True) -> None:
    """Register a provider instance, class or zero-argument factory."""
    key = str(name).strip()
    if not key:
        raise ProviderError("provider name must not be empty")
    if key in _PROVIDERS and not replace:
        raise ProviderError(f"provider {key!r} is already registered")
    if isinstance(provider, type) or (callable(provider) and not hasattr(provider, "embed")):
        _FACTORIES[key] = provider          # type: ignore[assignment]
        _PROVIDERS.pop(key, None)
    else:
        _PROVIDERS[key] = provider
        _FACTORIES.pop(key, None)


def unregister_provider(name: str) -> None:
    _PROVIDERS.pop(name, None)
    _FACTORIES.pop(name, None)


def get_provider(name: str | None = None) -> ModelProvider:
    """Return the configured provider (cached), raising a clear error if unknown."""
    key = (name or getattr(CFG, "provider", "") or "llama_cpp").strip()
    if key in _PROVIDERS:
        return _PROVIDERS[key]
    factory = _FACTORIES.get(key)
    if factory is None:
        register_builtins()
        factory = _FACTORIES.get(key)
    if factory is None:
        known = ", ".join(sorted(available_providers())) or "none"
        raise ProviderError(
            f"unknown model provider {key!r} (available: {known})")
    try:
        provider = factory() if isinstance(factory, type) else factory()
    except Exception as exc:                       # pragma: no cover
        raise ProviderError(f"could not initialise provider {key!r}: {exc}") from exc
    if not isinstance(provider, ModelProvider):
        missing = [m for m in ("embed", "generate", "stream", "vision")
                   if not callable(getattr(provider, m, None))]
        if missing:
            raise ProviderError(
                f"provider {key!r} is missing methods: {', '.join(missing)}")
    _PROVIDERS[key] = provider
    return provider


def available_providers() -> dict[str, str]:
    """name -> human label for settings / diagnostics."""
    register_builtins()
    out: dict[str, str] = {}
    for key in sorted(set(_PROVIDERS) | set(_FACTORIES)):
        inst = _PROVIDERS.get(key)
        if inst is not None:
            out[key] = str(getattr(inst, "label", key))
        else:
            factory = _FACTORIES[key]
            out[key] = str(getattr(factory, "label", key))
    return out


def active_provider() -> ModelProvider:
    return get_provider()


def register_builtins() -> None:
    if "llama_cpp" not in _PROVIDERS and "llama_cpp" not in _FACTORIES:
        _FACTORIES["llama_cpp"] = LlamaCppProvider


register_builtins()
