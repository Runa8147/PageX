"""Reader service: document metadata, pages, blocks, LaTeX, edits, export."""
from __future__ import annotations

import logging
from pathlib import Path

from ..core import blocks as _blocks
from ..core import latex_export as _latex
from ..core import pipeline as _pipeline

log = logging.getLogger(__name__)


class ReaderService:
    """Everything the Reader screen needs, without exposing the store."""

    def __init__(self, store, provider=None):
        self.store = store
        self.provider = provider

    # -- reads -----------------------------------------------------------
    def document(self, doc_id: str) -> dict | None:
        return self.store.get_document(doc_id)

    def pages(self, doc_id: str) -> list[dict]:
        return list(self.store.get_pages(doc_id) or [])

    def blocks(self, *, doc_id: str | None = None,
               page_id: str | None = None) -> list[dict]:
        return list(self.store.get_blocks(doc_id=doc_id, page_id=page_id) or [])

    def blocks_by_ids(self, ids) -> dict[str, dict]:
        return self.store.blocks_by_ids(ids)

    def block_kinds(self) -> tuple[str, ...]:
        return tuple(_blocks.BLOCK_KINDS)

    def artifact_path(self, value):
        from .media import artifact_path
        return artifact_path(value)

    def annotated_tex(self, doc_id: str) -> str:
        doc = _blocks.document_from_store(self.store, doc_id)
        if doc is None:
            return ""
        return _blocks.blocks_to_annotated_tex(doc)

    # -- writes ----------------------------------------------------------
    def save_block(self, payload: dict) -> dict:
        result = _pipeline.save_block_edit(
            self.store, payload["block_id"], text=payload.get("text", ""),
            latex=payload.get("latex", ""), kind=payload.get("kind", "paragraph"))
        return result

    def export(self, doc_id: str, out_path: str | Path, fmt: str,
               pdf_layout: str = "organized") -> str:
        doc = _blocks.document_from_store(self.store, doc_id)
        if doc is None:
            raise ValueError("document could not be loaded")
        path = _latex.export_document(doc, out_path, fmt, pdf_layout=pdf_layout)
        return str(path)
