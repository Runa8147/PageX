"""Thumbnail/artifact path resolution shared by the GUI-facing services.

Views receive resolved filesystem paths; they never touch SQLite or config
paths themselves.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ..core.config import CFG

log = logging.getLogger(__name__)


def artifact_path(value) -> Path | None:
    """Resolve an artifact path stored relative to ``artifacts`` or absolute."""
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = CFG.artifacts_dir / path
    return path if path.exists() else None


def _page_meta(page: dict | None) -> dict:
    meta = (page or {}).get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta or "{}")
        except Exception:
            meta = {}
    return meta if isinstance(meta, dict) else {}


def doc_thumbnail(store, doc_id: str) -> Path | None:
    """First-page thumbnail (or full page image) for a library row."""
    try:
        pages = store.get_pages(doc_id)
        if not pages:
            return None
        page = pages[0]
        meta = _page_meta(page)
        for candidate in (meta.get("thumb"), page.get("image_path")):
            path = artifact_path(candidate)
            if path is not None:
                return path
    except Exception:
        log.debug("thumbnail lookup failed for %s", doc_id, exc_info=True)
    return None


def citation_thumbnail(store, citation: dict) -> Path | None:
    """Thumbnail for a citation's page (used in source/result cards)."""
    page = None
    try:
        page_id = citation.get("page_id")
        if page_id:
            page = store.get_page(str(page_id))
        elif citation.get("doc_id") and citation.get("page_no"):
            for candidate_page in store.get_pages(str(citation["doc_id"])):
                if int(candidate_page.get("page_no") or 0) == \
                        int(citation["page_no"]):
                    page = candidate_page
                    break
    except Exception:
        page = None
    meta = _page_meta(page)
    candidates = [meta.get("thumb"), citation.get("image_path"),
                  (page or {}).get("image_path")]
    for image in candidates:
        path = artifact_path(image)
        if path is not None:
            return path
    return None
