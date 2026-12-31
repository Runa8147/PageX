"""ReaderPresenter - loads one document's pages, blocks and LaTeX."""
from __future__ import annotations

from .base import Emitter


class ReaderPresenter(Emitter):
    def __init__(self, service=None):
        super().__init__()
        self.service = service
        self.doc_id: str | None = None
        self.doc: dict = {}
        self.pages: list[dict] = []
        self.blocks: list[dict] = []
        self.source: str = ""

    def open(self, doc_id: str) -> bool:
        if self.service is None:
            return False
        doc = self.service.document(doc_id)
        if not doc:
            return False
        self.doc_id = doc_id
        self.doc = doc
        self.pages = self.service.pages(doc_id)
        self.blocks = self.service.blocks(doc_id=doc_id)
        self.source = self.service.annotated_tex(doc_id)
        self.emit("opened", self)
        return True

    def refresh(self) -> bool:
        return self.open(self.doc_id) if self.doc_id else False

    def clear(self) -> None:
        self.doc_id = None
        self.doc = {}
        self.pages = []
        self.blocks = []
        self.source = ""
        self.emit("cleared", self)

    def blocks_for_page(self, page_id: str | None) -> list[dict]:
        if not page_id or self.service is None:
            return []
        return self.service.blocks(page_id=page_id)

    def meta_text(self) -> str:
        status = str(self.doc.get("status") or "")
        bits = [f"{len(self.pages)} page(s)", f"{len(self.blocks)} block(s)"]
        if status and status != "ready":
            bits.append(status)
        return " · ".join(bits)

    @property
    def title(self) -> str:
        return str(self.doc.get("title") or self.doc_id or "No document open")
