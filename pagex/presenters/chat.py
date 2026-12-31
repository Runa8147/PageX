"""ChatPresenter - state machine for Ask / Find passages.

Events emitted:
  ``changed``        generic state change
  ``busy``           (busy: bool)
  ``message``        (who: str, text: str, raw: bool)
  ``token``          (text: str)          streaming delta
  ``stage``          (stage: str)
  ``answer``         (answer: str, citations: list[dict], elapsed: float)
  ``results``        (result: SearchResult)
  ``error``          (message: str)
  ``mode``           (mode: str)
  ``session``        (session_id: str)
"""
from __future__ import annotations

import html
import logging
from typing import Sequence

from .base import Emitter

log = logging.getLogger(__name__)

MODE_ANSWER = "answer"
MODE_FIND = "find"

STAGE_LABELS = {
    "searching": "Searching your library",
    "embedding": "Embedding query",
    "model": "Loading model",
    "generating": "Writing answer",
    "done": "Done",
    "thinking": "Thinking",
    "reading": "Reading sources",
}


class ChatPresenter(Emitter):
    """Owns chat transcript state, mode, session, busy/streaming status."""

    def __init__(self, service=None):
        super().__init__()
        self.service = service
        self.mode = MODE_ANSWER
        self.busy = False
        self.stage = ""
        self.session_id: str | None = None
        self.messages: list[tuple[str, str, bool]] = []
        self.citations: list[dict] = []
        self.results = None
        self.error: str = ""
        self.elapsed: float = 0.0
        self.streaming_text: str = ""
        self.tokens_received: int = 0

    # -- helpers ---------------------------------------------------------
    @property
    def stage_label(self) -> str:
        if not self.stage:
            return "Working"
        return STAGE_LABELS.get(self.stage, self.stage.title())

    @property
    def status_text(self) -> str:
        if self.mode == MODE_FIND and self.busy:
            return "Searching passages"
        if self.stage == "generating":
            if self.tokens_received:
                return f"Writing answer · {self.tokens_received} tokens"
            return "Writing answer"
        return self.stage_label

    def ensure_session(self) -> str:
        if not self.session_id:
            if self.service is not None:
                self.session_id = self.service.new_session()
            else:
                self.session_id = "sess-local"
            self.emit("session", self.session_id)
        return self.session_id

    # -- modes / session -------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in (MODE_ANSWER, MODE_FIND):
            mode = MODE_ANSWER
        self.mode = mode
        self.emit("mode", mode)
        self.emit("changed", self)

    def set_find_mode(self, query: str | None = None) -> None:
        self.set_mode(MODE_FIND)
        if query is not None:
            self.emit("query", query)

    def new_session(self) -> None:
        self.session_id = None
        self.messages = []
        self.citations = []
        self.results = None
        self.error = ""
        self.elapsed = 0.0
        self.streaming_text = ""
        self.tokens_received = 0
        self.busy = False
        self.stage = ""
        self.emit("session", "")
        self.emit("busy", False)
        self.emit("changed", self)

    def load_session(self, session_id: str, history: Sequence[dict]) -> None:
        """Restore a previous conversation from persisted history."""
        self.session_id = session_id
        self.messages = []
        citations: list[dict] = []
        for m in history or []:
            role = str(m.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            who = "you" if role == "user" else "pagex"
            self.messages.append((who, str(m.get("content") or ""), False))
            if role == "assistant":
                cited = m.get("citations") or []
                if isinstance(cited, list) and cited:
                    citations = [dict(c) for c in cited if isinstance(c, dict)]
        self.citations = citations
        self.busy = False
        self.stage = ""
        self.error = ""
        self.streaming_text = ""
        self.tokens_received = 0
        self.emit("session", session_id)
        self.emit("busy", False)
        self.emit("loaded", self)
        self.emit("changed", self)

    # -- request creation -----------------------------------------------
    def begin_ask(self, query: str,
                  doc_ids: Sequence[str] | None = None) -> dict | None:
        self.set_mode(MODE_ANSWER)
        query = (query or "").strip()
        if not query or self.busy:
            return None
        self.busy = True
        self.error = ""
        self.elapsed = 0.0
        self.streaming_text = ""
        self.tokens_received = 0
        self.stage = "thinking"
        self.messages.append(("you", query, False))
        session_id = self.ensure_session()
        self.emit("message", "you", query, False)
        self.emit("busy", True)
        self.emit("stage", self.stage)
        self.emit("changed", self)
        return {"query": query, "session_id": session_id,
                "doc_ids": list(doc_ids or [])}

    def begin_search(self, query: str) -> dict | None:
        query = (query or "").strip()
        if not query or self.busy:
            return None
        self.set_mode(MODE_FIND)
        self.busy = True
        self.error = ""
        self.stage = "searching"
        self.emit("busy", True)
        self.emit("stage", self.stage)
        self.emit("changed", self)
        return {"query": query}

    # -- live status -----------------------------------------------------
    def on_stage(self, stage: str) -> None:
        self.stage = str(stage or "")
        self.emit("stage", self.stage)
        self.emit("changed", self)

    def on_token(self, token: str) -> None:
        if not token:
            return
        self.streaming_text += token
        self.tokens_received += 1
        if self.stage != "generating":
            self.stage = "generating"
            self.emit("stage", self.stage)
        self.emit("token", token)
        self.emit("changed", self)

    # -- completions -----------------------------------------------------
    def complete_answer(self, result) -> None:
        self.busy = False
        self.stage = "done"
        answer = str(getattr(result, "answer", "") or self.streaming_text
                     or "(no answer)")
        raw_citations = list(getattr(result, "citations", []) or [])
        citations = [c.to_dict() if hasattr(c, "to_dict") else dict(c)
                     for c in raw_citations]
        self.citations = citations
        self.elapsed = float(getattr(result, "seconds", 0.0) or 0.0)
        sid = getattr(result, "session_id", "") or ""
        if sid:
            self.session_id = sid
        self.messages.append(("pagex", answer, False))
        self.streaming_text = ""
        self.emit("busy", False)
        self.emit("answer", answer, citations, self.elapsed)
        self.emit("changed", self)

    def complete_search(self, result) -> None:
        self.busy = False
        self.stage = "done"
        self.results = result
        self.emit("busy", False)
        self.emit("results", result)
        self.emit("changed", self)

    def fail(self, message: str) -> None:
        self.busy = False
        self.stage = ""
        self.error = str(message)
        self.streaming_text = ""
        self.messages.append(
            ("pagex", f"error: {html.escape(str(message))}", True))
        self.emit("busy", False)
        self.emit("error", str(message))
        self.emit("changed", self)

    def append_error(self, message: str) -> None:
        """Record a local (non-worker) error without touching busy state."""
        self.messages.append(
            ("pagex", f"error: {html.escape(str(message))}", True))
        self.emit("error", str(message))

    def stage_duration_text(self, seconds: float | None = None) -> str:
        if seconds is None:
            return self.stage_label
        return f"{self.stage_label} · {seconds:.1f}s"
