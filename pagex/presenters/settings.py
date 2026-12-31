"""SettingsPresenter - validated read/write of runtime settings."""
from __future__ import annotations

from .base import Emitter


class SettingsPresenter(Emitter):
    def __init__(self, service):
        super().__init__()
        self.service = service
        self.errors: list[str] = []
        self.saved_path: str = ""
        self.message: str = ""

    def snapshot(self) -> dict:
        return self.service.snapshot()

    def validate(self, values: dict) -> list[str]:
        self.errors = list(self.service.validate(values) or [])
        self.emit("validated", self.errors)
        return self.errors

    def save(self, values: dict) -> bool:
        """Persist values; returns True on success and keeps errors for UI."""
        try:
            path = self.service.apply(values)
        except Exception as exc:
            self.errors = [str(exc)]
            self.message = f"save failed: {exc}"
            self.emit("error", self.errors)
            return False
        self.errors = []
        self.saved_path = str(path)
        self.message = (
            f"wrote {path} · applied to new sessions; already-loaded "
            "models are evicted on next use (ModelSlot).")
        self.emit("saved", self.saved_path)
        return True
