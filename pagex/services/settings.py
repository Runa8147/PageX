"""Settings service: validated snapshot/apply around ``Config``."""
from __future__ import annotations

import json
import logging
from dataclasses import fields
from pathlib import Path

from ..core import model_manifest as _mm
from ..core.config import CFG, ConfigError
from ..core.providers import available_providers

log = logging.getLogger(__name__)

#: editable fields, grouped exactly like the settings dialog
RUNTIME_FIELDS = (
    "n_threads", "tier", "vlm_max_side", "vlm_max_tokens",
    "llm_max_tokens", "kv_q8", "top_k", "chunk_tokens", "watch",
)
MODEL_FIELDS = (
    "vlm_gguf", "vlm_mmproj", "llm_gguf", "llm_fallback_gguf",
    "embed_gguf", "embed_alt_gguf", "provider",
)


class SettingsService:
    """Headless settings operations used by the dialog and the presenter."""

    def __init__(self, cfg=CFG):
        self.cfg = cfg

    @property
    def models_dir(self) -> Path:
        return self.cfg.models_dir

    @property
    def artifacts_dir(self) -> Path:
        return self.cfg.artifacts_dir

    def bench(self) -> dict:
        try:
            return json.loads(Path(self.cfg.bench_path).read_text(encoding="utf-8"))
        except Exception:
            return {}

    def providers(self) -> dict[str, str]:
        return available_providers()

    def snapshot(self) -> dict:
        """Current editable values grouped for the dialog."""
        data = {
            k: getattr(self.cfg, k)
            for k in RUNTIME_FIELDS + MODEL_FIELDS
            if hasattr(self.cfg, k)
        }
        data["models"] = {k: getattr(self.cfg, k) for k in MODEL_FIELDS
                          if hasattr(self.cfg, k)}
        data["providers"] = self.providers()
        data["bench"] = self.bench()
        data["errors"] = self.cfg.validate()
        return data

    # -- model pack / manifest operations ---------------------------------
    def model_entries(self) -> list[dict]:
        """Manifest rows enriched with the on-disk state (no hashing)."""
        out: list[dict] = []
        for e in _mm.load_manifest():
            p = _mm.local_path(e, self.cfg.models_dir)
            if not p.exists():
                state, detail = "missing", "not downloaded yet"
            elif e.size_bytes and p.stat().st_size != e.size_bytes:
                state, detail = ("bad size",
                                 f"{p.stat().st_size} != {e.size_bytes} bytes")
            else:
                state, detail = "present", p.name
            out.append({
                "key": e.key, "role": e.role, "config_key": e.config_key,
                "required": e.required, "tier": e.tier,
                "size_bytes": e.size_bytes, "state": state, "detail": detail,
            })
        return out

    def download_models(self, keys=None, *, tier: int | None = None,
                        progress=None) -> list[dict]:
        entries = _mm.load_manifest()
        if keys:
            entries = _mm.select(entries, list(keys))
        elif tier is not None:
            entries = _mm.select(entries, tier=tier)
        return _mm.download(entries, dest_dir=self.cfg.models_dir,
                            progress=progress)

    def verify_models(self, keys=None, *, hash_files: bool = True,
                      progress=None) -> list[dict]:
        entries = _mm.load_manifest()
        if keys:
            entries = _mm.select(entries, list(keys))
        return _mm.verify(entries, dest_dir=self.cfg.models_dir,
                          hash_files=hash_files, progress=progress)

    def install_model_pack(self, path: str | Path) -> list[dict]:
        return _mm.install_pack(path, dest_dir=self.cfg.models_dir)

    def summarize_model_results(self, results) -> dict[str, int]:
        return _mm.status_summary(list(results or []))

    def model_exists(self, key: str) -> bool:
        try:
            return self.cfg.model_path(key).exists()
        except Exception:
            return False

    def validate(self, values: dict) -> list[str]:
        """Validate without mutating the live config."""
        candidate = type(self.cfg)()
        for f in fields(candidate):
            if hasattr(self.cfg, f.name):
                setattr(candidate, f.name, getattr(self.cfg, f.name))
        for key, value in values.items():
            if key in MODEL_FIELDS or key in RUNTIME_FIELDS:
                if hasattr(candidate, key):
                    setattr(candidate, key, value)
        return candidate.validate()

    def apply(self, values: dict) -> Path:
        """Validate, write to the live CFG object and persist to TOML."""
        errors = self.validate(values)
        if errors:
            raise ConfigError("\n".join(errors))
        for key, value in values.items():
            if key in MODEL_FIELDS or key in RUNTIME_FIELDS:
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)
        return self.cfg.save()
