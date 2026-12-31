"""Headless MVP presenters (no Qt imports, unit-testable in milliseconds).

A presenter owns the state and rules for one screen and exposes tiny events
(``subscribe("changed", fn)``).  PyQt views are thin adapters: they forward
user gestures to the presenter and re-render when an event fires.
"""
from __future__ import annotations

from .base import Emitter
from .chat import ChatPresenter
from .library import LibraryPresenter
from .reader import ReaderPresenter
from .settings import SettingsPresenter

__all__ = [
    "Emitter", "ChatPresenter", "LibraryPresenter", "ReaderPresenter",
    "SettingsPresenter",
]
