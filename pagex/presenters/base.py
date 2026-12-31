"""Tiny observer primitive shared by all presenters."""
from __future__ import annotations

import logging
from typing import Callable

log = logging.getLogger(__name__)


class Emitter:
    """Synchronous named-event emitter with safe listener isolation."""

    def __init__(self) -> None:
        self._listeners: dict[str, list[Callable]] = {}

    def subscribe(self, event: str, fn: Callable) -> Callable:
        """Register *fn* for *event*; returns an unsubscribe callable."""
        self._listeners.setdefault(event, []).append(fn)

        def _off() -> None:
            try:
                self._listeners.get(event, []).remove(fn)
            except ValueError:
                pass

        return _off

    def emit(self, event: str, *args) -> None:
        for fn in list(self._listeners.get(event, [])):
            try:
                fn(*args)
            except Exception:                      # pragma: no cover
                log.exception("listener for %r failed", event)
