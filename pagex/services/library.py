"""Library service: the write/read use-cases behind the Library screen."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Sequence

from ..core import pipeline as _pipeline
from ..core import watch as _watch
from .media import doc_thumbnail

log = logging.getLogger(__name__)


class LibraryService:
    """Owns document listing, import/ingest, deletion and watch scanning."""

    def __init__(self, store, provider=None):
        self.store = store
        self.provider = provider

    # -- reads -----------------------------------------------------------
    def list_documents(self) -> list[dict]:
        return list(self.store.list_documents() or [])

    def thumbnail(self, doc_id: str):
        return doc_thumbnail(self.store, doc_id)

    def stats(self) -> dict:
        docs = self.list_documents()
        try:
            kg = self.store.kg_stats()
        except Exception:
            kg = {"nodes": 0, "edges": 0}
        return {
            "documents": len(docs),
            "chunks": self.store.count_chunks(),
            "kg_nodes": int(kg.get("nodes") or 0),
            "kg_edges": int(kg.get("edges") or 0),
        }

    # -- scanning / import ----------------------------------------------
    def scan_folder(self, folder: str | Path) -> list[Path]:
        return list(_watch.scan(Path(folder)))

    def expand_paths(self, entries: Sequence[str | Path]) -> list[Path]:
        files: list[Path] = []
        for entry in entries:
            path = Path(entry)
            if path.is_dir():
                files.extend(self.scan_folder(path))
            elif path.is_file():
                files.append(path)
        return files

    def reserve_documents(self, paths: Sequence[Path]) -> None:
        """Make import rows visible immediately, before the first page lands."""
        from ..core.preprocess import page_count
        from ..core.store import new_id
        for path in paths:
            resolved = Path(path).resolve()
            if not resolved.exists() or self.store.find_document_by_source(
                    str(resolved)):
                continue
            n_pages = 0
            try:
                n_pages = page_count(resolved)
            except Exception:
                pass
            self.store.put_document(new_id("doc"), resolved.stem, str(resolved),
                                    _pipeline.infer_kind(resolved),
                                    n_pages=n_pages, status="queued")

    def ingest_paths(self, paths: Sequence[Path], *, progress=None,
                     on_page=None, cancel=None) -> list:
        kwargs = {"store": self.store, "progress": progress, "on_page": on_page}
        if self.provider is not None:
            kwargs["vision_fn"] = self.provider.vision
            kwargs["generate_fn"] = self.provider.generate
            kwargs["embed_fn"] = self.provider.embed
        if cancel is not None:
            kwargs["cancel"] = cancel
        return _pipeline.ingest_paths(list(paths), **kwargs)

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)

    def make_watch_state(self, folder: Path, debounce_s: float = 0.5):
        return _watch.WatchState(folder, debounce_s=debounce_s)
