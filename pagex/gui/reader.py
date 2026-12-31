"""Reader canvas: page rail + document canvas + block inspector.

The old app split this across a Viewer tab, an Editor tab and a LaTeX tab.
Here the page, its blocks and the derived LaTeX live in one workspace.  Data
access and state live in :class:`ReaderPresenter` + :class:`ReaderService`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QPlainTextEdit,
                             QPushButton, QSplitter, QVBoxLayout, QWidget)

from ..presenters.reader import ReaderPresenter
from ..services.reader import ReaderService
from .editor import BlockEditor
from .viewer import PageViewer

log = logging.getLogger(__name__)


class ReaderView(QWidget):
    backRequested = pyqtSignal()
    askRequested = pyqtSignal(str)                 # doc_id
    exportRequested = pyqtSignal()

    def __init__(self, store, parent=None, *, service=None, presenter=None):
        super().__init__(parent)
        self.store = store
        self.service = service or ReaderService(store)
        self.presenter = presenter or ReaderPresenter(self.service)
        self.doc_id: str | None = None
        self._pages: list[dict] = []
        self._blocks: list[dict] = []
        self._build()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.back_btn = QPushButton("←  Library")
        self.back_btn.setObjectName("ghostButton")
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.backRequested.emit)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        self.title_label = QLabel("No document open")
        self.title_label.setObjectName("readerTitle")
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("muted")
        titles.addWidget(self.title_label)
        titles.addWidget(self.meta_label)
        self.ask_btn = QPushButton("Ask this document")
        self.ask_btn.setProperty("primary", True)
        self.ask_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ask_btn.clicked.connect(
            lambda: self.doc_id and self.askRequested.emit(self.doc_id))
        self.source_btn = QPushButton("LaTeX")
        self.source_btn.setObjectName("ghostButton")
        self.source_btn.setToolTip("View the annotated LaTeX source")
        self.source_btn.clicked.connect(self.open_source)
        self.export_btn = QPushButton("Export")
        self.export_btn.setObjectName("ghostButton")
        self.export_btn.clicked.connect(self.exportRequested.emit)
        self.inspector_btn = QPushButton("Inspector")
        self.inspector_btn.setObjectName("ghostButton")
        self.inspector_btn.setCheckable(True)
        self.inspector_btn.setChecked(True)
        self.inspector_btn.toggled.connect(self._toggle_inspector)
        bar.addWidget(self.back_btn)
        bar.addSpacing(4)
        bar.addLayout(titles)
        bar.addStretch(1)
        bar.addWidget(self.inspector_btn)
        bar.addWidget(self.source_btn)
        bar.addWidget(self.export_btn)
        bar.addWidget(self.ask_btn)
        root.addLayout(bar)

        body = QSplitter(Qt.Orientation.Horizontal)
        body.setChildrenCollapsible(False)
        self.pages_list = QListWidget()
        self.pages_list.setObjectName("pageRail")
        self.pages_list.setIconSize(QSize(62, 84))
        self.pages_list.setFixedWidth(108)
        self.pages_list.currentRowChanged.connect(self._on_page_row)
        body.addWidget(self.pages_list)

        self.viewer = PageViewer()
        self.viewer.pageChanged.connect(self._on_viewer_page)
        body.addWidget(self.viewer)

        self.inspector = QFrame()
        self.inspector.setObjectName("panel")
        self.inspector.setMinimumWidth(360)
        self.inspector.setMaximumWidth(470)
        il = QVBoxLayout(self.inspector)
        il.setContentsMargins(10, 10, 10, 10)
        self.editor = BlockEditor(self.store, compact=True, service=self.service)
        il.addWidget(self.editor)
        body.addWidget(self.inspector)

        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        body.setStretchFactor(2, 0)
        body.setSizes([108, 700, 400])
        root.addWidget(body, 1)

        self.source_edit = QPlainTextEdit()
        self.source_edit.setReadOnly(True)
        self.source_edit.setPlaceholderText(
            "Annotated LaTeX appears here after a document is opened.")

        self.viewer.blockSelected.connect(self.editor.select_block)
        self.editor.blockSelected.connect(
            lambda bid: self.viewer.highlight_block(bid, select=True))

    # ------------------------------------------------------------------
    def _apply_presenter(self, *, reset: bool = False) -> None:
        p = self.presenter
        self.doc_id = p.doc_id
        self._pages = list(p.pages)
        self._blocks = list(p.blocks)
        self.title_label.setText(p.title)
        self._fill_page_rail()
        self.viewer.set_document(self._pages, self._blocks)
        page = self.viewer.current_page()
        self.editor.set_page(page.get("page_id") if page else None)
        self.source_edit.setPlainText(p.source)
        self.export_btn.setEnabled(bool(p.source))
        self.meta_label.setText(p.meta_text())
        if reset:
            self.inspector.setVisible(self.inspector_btn.isChecked())

    def set_document(self, doc_id: str) -> None:
        if not self.presenter.open(doc_id):
            return
        self._apply_presenter(reset=True)

    def clear(self) -> None:
        self.presenter.clear()
        self.doc_id = None
        self._pages = []
        self._blocks = []
        self.title_label.setText("No document open")
        self.meta_label.setText("")
        self.pages_list.clear()
        self.viewer.set_document([], [])
        self.editor.set_page(None)
        self.source_edit.clear()
        self.export_btn.setEnabled(False)

    def refresh(self) -> None:
        """Reload pages/blocks while indexing, preserving the current page."""
        if not self.doc_id:
            return
        page = self.viewer.current_page()
        current_no = int(page["page_no"]) if page else 1
        if not self.presenter.refresh():
            return
        self.doc_id = self.presenter.doc_id
        self._pages = list(self.presenter.pages)
        self._blocks = list(self.presenter.blocks)
        self.title_label.setText(self.presenter.title)
        self._fill_page_rail()
        self.viewer.set_document(self._pages, self._blocks)
        self.viewer.goto(max(0, min(current_no - 1, len(self._pages) - 1)))
        page = self.viewer.current_page()
        self.editor.set_page(page.get("page_id") if page else None)
        self.source_edit.setPlainText(self.presenter.source)
        self.export_btn.setEnabled(bool(self.presenter.source))
        self.meta_label.setText(self.presenter.meta_text())

    def show_citation(self, citation: dict) -> None:
        if not self.doc_id:
            return
        self.viewer.show_citation(citation)
        self._sync_rail()

    def open_source(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Annotated LaTeX · {self.title_label.text()}")
        dlg.resize(900, 700)
        lay = QVBoxLayout(dlg)
        edit = QPlainTextEdit()
        edit.setReadOnly(True)
        edit.setPlainText(self.source_edit.toPlainText())
        edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        lay.addWidget(edit)
        dlg.exec()

    # ------------------------------------------------------------------
    def _fill_page_rail(self) -> None:
        self.pages_list.blockSignals(True)
        self.pages_list.clear()
        for page in self._pages:
            item = QListWidgetItem(str(page.get("page_no")))
            item.setData(Qt.ItemDataRole.UserRole, int(page.get("page_no") or 0))
            thumb = self._thumb(page)
            if thumb is not None:
                item.setIcon(QIcon(thumb))
            item.setToolTip(f"Page {page.get('page_no')}")
            self.pages_list.addItem(item)
        self.pages_list.blockSignals(False)
        self._sync_rail()

    def _thumb(self, page: dict) -> QPixmap | None:
        meta = page.get("meta") or {}
        if isinstance(meta, str):
            import json
            try:
                meta = json.loads(meta or "{}")
            except Exception:
                meta = {}
        candidates = [meta.get("thumb"), page.get("image_path")]
        for candidate in candidates:
            path = self.service.artifact_path(candidate)
            if path is None:
                continue
            pix = QPixmap(str(path))
            if not pix.isNull():
                return pix.scaled(62, 84, Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation)
        return None

    def _sync_rail(self) -> None:
        self.pages_list.blockSignals(True)
        page = self.viewer.current_page()
        if page:
            for row in range(self.pages_list.count()):
                if self.pages_list.item(row).data(Qt.ItemDataRole.UserRole) == \
                        int(page.get("page_no") or 0):
                    self.pages_list.setCurrentRow(row)
                    break
        self.pages_list.blockSignals(False)

    def _on_page_row(self, row: int) -> None:
        if 0 <= row < len(self._pages):
            self.viewer.goto(row)

    def _on_viewer_page(self, page_no: int) -> None:
        self._sync_rail()
        page = self.viewer.current_page()
        self.editor.set_page(page.get("page_id") if page else None)

    def _toggle_inspector(self, on: bool) -> None:
        self.inspector.setVisible(bool(on))

    def _update_meta(self) -> None:
        self.meta_label.setText(self.presenter.meta_text())

    def _reload_source(self) -> None:
        if not self.doc_id:
            self.source_edit.clear()
            return
        source = self.service.annotated_tex(self.doc_id)
        self.presenter.source = source
        if source:
            self.source_edit.setPlainText(source)
            self.export_btn.setEnabled(True)
        else:
            self.source_edit.clear()
            self.export_btn.setEnabled(False)
