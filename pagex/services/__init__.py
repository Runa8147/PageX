"""Application services: the use-cases behind every GUI screen.

Widgets and presenters never touch SQLite, llama.cpp or the filesystem
directly; they call one of the small service objects in this package.  That
keeps the data-access layer swappable and makes the presenters testable
headlessly.
"""
from __future__ import annotations

from .chat import ChatService
from .library import LibraryService
from .reader import ReaderService
from .runtime import RuntimeService
from .settings import SettingsService

__all__ = ["ChatService", "LibraryService", "ReaderService", "RuntimeService",
           "SettingsService"]
