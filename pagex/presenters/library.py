"""LibraryPresenter - document list, filter and aggregate stats."""
from __future__ import annotations

from .base import Emitter


class LibraryPresenter(Emitter):
    def __init__(self, service=None):
        super().__init__()
        self.service = service
        self.docs: list[dict] = []
        self.filter_text: str = ""
        self.stats: dict = {"documents": 0, "chunks": 0,
                            "kg_nodes": 0, "kg_edges": 0}
        self.busy: bool = False
        self.selected: str | None = None

    # -- loads -----------------------------------------------------------
    def load(self, docs, stats: dict | None = None) -> None:
        self.docs = list(docs or [])
        if stats is not None:
            self.stats = dict(stats)
        else:
            self.stats = {**self.stats, "documents": len(self.docs)}
        if self.selected and not any(
                str(d.get("doc_id")) == self.selected for d in self.docs):
            self.selected = None
        self.emit("changed", self)

    def set_filter(self, text: str) -> None:
        self.filter_text = str(text or "").strip().lower()
        self.emit("changed", self)

    def filtered_docs(self) -> list[dict]:
        if not self.filter_text:
            return list(self.docs)
        return [d for d in self.docs
                if self.filter_text in str(d.get("title", "")).lower()]

    @property
    def is_empty(self) -> bool:
        return not self.docs

    @property
    def subtitle(self) -> str:
        if not self.docs:
            return "Your offline document workspace"
        return f"{len(self.docs)} document(s) · local and private"

    def hint_text(self, shown: int | None = None) -> str:
        count = len(self.filtered_docs()) if shown is None else shown
        if self.filter_text:
            return f"{count} of {len(self.docs)} document(s)"
        return f"{len(self.docs)} document(s) indexed"

    # -- mutations -------------------------------------------------------
    def select(self, doc_id: str | None) -> None:
        self.selected = doc_id
        self.emit("selection", doc_id)

    def update_status(self, doc_id: str, status: str) -> None:
        for doc in self.docs:
            if doc.get("doc_id") == doc_id:
                doc["status"] = status
                break
        self.emit("changed", self)

    def set_busy(self, busy: bool) -> None:
        self.busy = bool(busy)
        self.emit("busy", self.busy)

    def find(self, doc_id: str) -> dict:
        return next((d for d in self.docs
                     if d.get("doc_id") == doc_id), {})
