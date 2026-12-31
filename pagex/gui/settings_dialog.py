"""Settings dialog: hardware probe summary, runtime knobs, models & provider.

Reads/writes go through :class:`SettingsService`; validation is performed on
a copy before anything touches the live ``CFG`` or ``pagex.toml``, and any
schema errors are shown inline (red) instead of silently writing bad config.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSpinBox, QTabWidget,
                             QVBoxLayout, QWidget)

from ..presenters.settings import SettingsPresenter
from ..services.settings import MODEL_FIELDS, RUNTIME_FIELDS, SettingsService

log = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Tabs: Runtime (probe + knobs), Models (GGUF paths + provider)."""

    def __init__(self, parent=None, *, service: SettingsService | None = None,
                 presenter: SettingsPresenter | None = None):
        super().__init__(parent)
        self.service = service or SettingsService()
        self.presenter = presenter or SettingsPresenter(self.service)
        self.snapshot = self.service.snapshot()
        self.setWindowTitle("PageX settings")
        self.resize(680, 520)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)

        tabs = QTabWidget()
        tabs.addTab(self._runtime_tab(), "Runtime")
        tabs.addTab(self._models_tab(), "Models")
        root.addWidget(tabs, 1)

        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        root.addWidget(self.note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # -- tabs ------------------------------------------------------------
    def _runtime_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        b = self.snapshot.get("bench") or {}
        llm = b.get("llm") or {}
        vlm = b.get("vlm") or {}
        embed = b.get("embed") or {}
        summary = (f'probe: {b.get("n_threads", "?")} thread(s), tier {b.get("tier", "?")}'
                   f' · LLM {llm.get("tok_per_s", "?")} tok/s ({llm.get("model", "?")})'
                   f' · VLM {vlm.get("seconds_per_page_est", "?")} s/page'
                   f' · embed {embed.get("texts_per_s", "?")} texts/s'
                   f' · peak RSS {b.get("rss_peak_gb", "?")} GB')
        probe = QLabel(summary)
        probe.setWordWrap(True)
        probe.setObjectName("probeBox")
        form.addRow("hardware", probe)

        self.threads_n = QSpinBox()
        self.threads_n.setRange(0, 32)
        self.threads_n.setValue(int(self.snapshot.get('n_threads', 0) or 0))
        self.threads_n.setToolTip("0 = follow bench.json")
        form.addRow("n_threads (pin)", self.threads_n)

        self.tier = QComboBox()
        self.tier.addItems(["auto", "1", "2", "3"])
        current = self.snapshot.get('tier') or "auto"
        self.tier.setCurrentIndex(max(0, self.tier.findText(current)))
        form.addRow("tier", self.tier)

        self.vlm_side = QSpinBox()
        self.vlm_side.setRange(256, 2048)
        self.vlm_side.setSingleStep(64)
        self.vlm_side.setValue(int(self.snapshot.get('vlm_max_side', 1280)))
        self.vlm_side.setToolTip("long edge handed to the VLM "
                                 "(tier 2/3 forces 768)")
        form.addRow("vlm_max_side", self.vlm_side)

        self.vlm_tokens = QSpinBox()
        self.vlm_tokens.setRange(256, 8192)
        self.vlm_tokens.setSingleStep(256)
        self.vlm_tokens.setValue(int(self.snapshot.get('vlm_max_tokens', 3072)))
        form.addRow("vlm_max_tokens", self.vlm_tokens)

        self.llm_tokens = QSpinBox()
        self.llm_tokens.setRange(64, 4096)
        self.llm_tokens.setSingleStep(64)
        self.llm_tokens.setValue(int(self.snapshot.get('llm_max_tokens', 1024)))
        form.addRow("llm_max_tokens", self.llm_tokens)

        self.kv_q8 = QCheckBox("quantised KV cache q8_0 (halves KV RAM; "
                               "needs flash attention)")
        self.kv_q8.setChecked(bool(self.snapshot.get('kv_q8', True)))
        form.addRow("kv cache", self.kv_q8)

        self.top_k = QSpinBox()
        self.top_k.setRange(1, 50)
        self.top_k.setValue(int(self.snapshot.get('top_k', 5)))
        form.addRow("top_k", self.top_k)

        self.chunk_tokens = QSpinBox()
        self.chunk_tokens.setRange(50, 2000)
        self.chunk_tokens.setSingleStep(50)
        self.chunk_tokens.setValue(int(self.snapshot.get('chunk_tokens', 400)))
        form.addRow("chunk_tokens", self.chunk_tokens)

        self.watch = QLineEdit(str(self.snapshot.get('watch', '')))
        browse = QPushButton("…")
        browse.clicked.connect(self._pick_watch)
        row = QHBoxLayout()
        row.addWidget(self.watch, 1)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("watch folder", holder)
        return w

    def _models_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self.provider_box = QComboBox()
        providers = self.snapshot.get("providers") or {"llama_cpp": "llama.cpp"}
        current_provider = str(self.snapshot.get('provider') or 'llama_cpp')
        for key, label in providers.items():
            self.provider_box.addItem(str(label), key)
        idx = self.provider_box.findData(current_provider)
        if idx < 0:
            self.provider_box.addItem(current_provider, current_provider)
            idx = self.provider_box.count() - 1
        self.provider_box.setCurrentIndex(idx)
        self.provider_box.setToolTip(
            "Model backend plugin (pagex.core.providers registry)")
        form.addRow("provider", self.provider_box)

        self.model_edits: dict[str, QLineEdit] = {}
        labels = {
            "vlm_gguf": "VLM (page → JSON)",
            "vlm_mmproj": "VLM projector",
            "llm_gguf": "Chat / assembly LLM",
            "llm_fallback_gguf": "Chat LLM fallback (tier ladder)",
            "embed_gguf": "Embedder",
            "embed_alt_gguf": "Embedder fallback",
        }
        for key, label in labels.items():
            edit = QLineEdit(str(self.snapshot.get(key, '')))
            exists = self.service.model_exists(key)
            edit.setProperty("modelState", "ok" if exists else "missing")
            btn = QPushButton("…")
            btn.setFixedWidth(38)
            btn.clicked.connect(lambda _=False, e=edit: self._pick_model(e))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(btn)
            holder = QWidget()
            holder.setLayout(row)
            form.addRow(label, holder)
            self.model_edits[key] = edit
        hint = QLabel("Green = found on disk. Use Tools → Download models… "
                      "for missing weights.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        form.addRow("", hint)
        return w

    # -- pickers ---------------------------------------------------------
    def _pick_watch(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Watch folder")
        if path:
            self.watch.setText(path)

    def _pick_model(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose GGUF", str(self.service.models_dir), "GGUF models (*.gguf)")
        if path:
            edit.setText(str(Path(path)))
            edit.setProperty("modelState", "ok")
            edit.style().unpolish(edit)
            edit.style().polish(edit)

    # -- persist ---------------------------------------------------------
    def _collect(self) -> dict:
        tier = self.tier.currentText()
        values = {
            "n_threads": int(self.threads_n.value()),
            "tier": "" if tier == "auto" else tier,
            "vlm_max_side": int(self.vlm_side.value()),
            "vlm_max_tokens": int(self.vlm_tokens.value()),
            "llm_max_tokens": int(self.llm_tokens.value()),
            "kv_q8": bool(self.kv_q8.isChecked()),
            "top_k": int(self.top_k.value()),
            "chunk_tokens": int(self.chunk_tokens.value()),
            "watch": self.watch.text().strip(),
            "provider": self.provider_box.currentData() or "llama_cpp",
        }
        for key, edit in self.model_edits.items():
            values[key] = edit.text().strip()
        return values

    def _show_errors(self, errors: list[str]) -> None:
        self.note.setObjectName("errorNote")
        self.note.setText("Please fix:\n  • " + "\n  • ".join(errors))
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)

    def _save(self) -> None:
        values = self._collect()
        if not self.presenter.save(values):
            self._show_errors(self.presenter.errors or ["save failed"])
            log.warning("settings validation failed: %s", self.presenter.errors)
            return
        self.note.setObjectName("muted")
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)
        self.note.setText(self.presenter.message)
        self.accept()
