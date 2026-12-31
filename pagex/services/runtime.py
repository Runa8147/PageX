"""Runtime service: model-slot status, resource hints and shutdown hooks.

Keeps the shell free of direct llama.cpp/model-manifest imports.
"""
from __future__ import annotations

from pathlib import Path

from ..core import models as _models
from ..core.config import CFG


def open_store(path=None):
    """Create the SQLite repository (composition helper for the app shell)."""
    from ..core.store import Store
    return Store(path) if path else Store()


def configure_logging(level: int = 30, logfile=None) -> None:
    from ..core.config import setup_logging
    setup_logging(level=level, logfile=logfile)


class RuntimeService:
    def __init__(self, cfg=CFG):
        self.cfg = cfg

    def model_status(self) -> dict:
        try:
            state = _models.HEAVY.state()
        except Exception:
            state = "unknown"
        try:
            rss = float(_models.rss_gb())
        except Exception:
            rss = 0.0
        return {
            "state": state,
            "rss_gb": rss,
            "tier": self.cfg.effective_tier,
            "threads": self.cfg.effective_threads,
        }

    def status_text(self) -> str:
        st = self.model_status()
        return (f'{st["state"]} · {st["rss_gb"]:.2f} GB · tier {st["tier"]} · '
                f'{st["threads"]} thread(s)')

    def sidebar_status_text(self) -> str:
        st = self.model_status()
        return f'{st["state"]} · tier {st["tier"]} · offline'

    def missing_models(self) -> list[str]:
        try:
            from ..core.model_manifest import missing_required
            return list(missing_required() or [])
        except Exception:
            return []

    def release_models(self) -> None:
        try:
            _models.HEAVY.release()
        except Exception:
            pass

    def db_name(self) -> str:
        return Path(self.cfg.db).name
