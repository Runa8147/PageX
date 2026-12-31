"""Chat/search service: grounded RAG answers, passage search, history."""
from __future__ import annotations

import logging
from typing import Callable, Sequence

from ..core import rag as _rag
from ..core import retrieve as _retrieve
from .media import citation_thumbnail

log = logging.getLogger(__name__)


class ChatService:
    """Read/write use-cases for the Ask screen."""

    def __init__(self, store, provider=None):
        self.store = store
        self.provider = provider

    def citation_thumbnail(self, citation: dict):
        """Resolved thumbnail path for a source card (or None)."""
        return citation_thumbnail(self.store, citation)

    # -- sessions / history ---------------------------------------------
    def new_session(self) -> str:
        return self.store.new_session()

    def sessions(self, limit: int = 20) -> list[dict]:
        try:
            return list(self.store.list_sessions(limit=limit) or [])
        except Exception:
            log.debug("session listing failed", exc_info=True)
            return []

    def history(self, session_id: str, limit: int = 20) -> list[dict]:
        try:
            return list(self.store.history(session_id, limit=limit) or [])
        except Exception:
            log.debug("history lookup failed", exc_info=True)
            return []

    # -- search ----------------------------------------------------------
    def search(self, query: str, *, doc_ids: Sequence[str] | None = None,
               k: int | None = None, embedder=None):
        return _retrieve.search(self.store, query, k=k,
                                doc_ids=list(doc_ids) if doc_ids else None,
                                embedder=embedder)

    # -- grounded answer -------------------------------------------------
    def answer(self, query: str, *, session_id: str | None = None,
               doc_ids: Sequence[str] | None = None, k: int | None = None,
               on_token: Callable[[str], None] | None = None,
               progress: Callable[[str], None] | None = None):
        return _rag.answer_query(
            self.store, query, session_id=session_id,
            doc_ids=list(doc_ids) if doc_ids else None, k=k,
            on_token=on_token, progress=progress, provider=self.provider)
