"""Library canvas: a minimal cloud-blue document workspace.

Bold page header, one quiet metrics strip, a clean document table and a
centered onboarding state.  State lives in :class:`LibraryPresenter`; this
module is only the Qt adapter.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QFileDialog, QFrame,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QMessageBox, QPushButton, QStackedWidget,
                             QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)

from ..presenters.library import LibraryPresenter
from ..services.library import LibraryService
from . import theme
from .animations import stagger_in

log = logging.getLogger(__name__)

COLUMNS = ("Title", "Pages", "Status", "Updated")
STATUS_LABELS = {"ready": "Ready", "indexing": "Indexing",
                 "enriching": "Enriching", "paused": "Paused",
                 "error": "Error", "pending": "Queued", "queued": "Queued",
                 "importing": "Importing"}


class LibraryView(QWidget):
    """Library canvas with metrics strip, table and onboarding state."""

    ingestRequested = pyqtSignal(list)            # [Path, ...]
    docSelected = pyqtSignal(str)                 # doc_id
    docDeleted = pyqtSignal(str)                  # doc_id
    watchToggled = pyqtSignal(bool)               # on/off
    refreshRequested = pyqtSignal()               # re-read documents table

    def __init__(self, store=None, parent=None, *, service=None,
                 presenter=None):
        super().__init__(parent)
        self.store = store
        self.service = service or (LibraryService(store) if store is not None
                                   else None)
        self.presenter = presenter or LibraryPresenter(self.service)
        self._watch_on = False
        self._entrance_done = False
        self._build()
        self.presenter.subscribe("changed", self._render)
        self._render(self.presenter)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)

        head = QHBoxLayout()
        head.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Library")
        title.setObjectName("heroTitle")
        self.subtitle = QLabel("Your offline document workspace")
        self.subtitle.setObjectName("heroSub")
        titles.addWidget(title)
        titles.addWidget(self.subtitle)
        head.addLayout(titles)
        head.addStretch(1)
        self.filter_edit = QLineEdit()
        self.filter_edit.setObjectName("filterEdit")
        self.filter_edit.setPlaceholderText("Search documents…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setFixedWidth(248)
        self.filter_edit.textChanged.connect(self.presenter.set_filter)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("ghostButton")
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.clicked.connect(self.refreshRequested.emit)
        self.ingest_btn = QPushButton("+  Import")
        self.ingest_btn.setProperty("primary", True)
        self.ingest_btn.setToolTip("Import images, PDFs or a folder")
        self.ingest_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ingest_btn.clicked.connect(self._pick_files)
        head.addWidget(self.filter_edit)
        head.addWidget(self.refresh_btn)
        head.addWidget(self.ingest_btn)
        root.addLayout(head)

        # -- quiet metrics strip -------------------------------------------
        stats_card = QFrame()
        self._stats_card = stats_card
        stats_card.setObjectName("statsStrip")
        sl = QHBoxLayout(stats_card)
        sl.setContentsMargins(22, 14, 22, 14)
        sl.setSpacing(0)
        self._stat_values: dict[str, QLabel] = {}
        self._stat_cards: list[QFrame] = [stats_card]
        for i, (key, label) in enumerate((
                ("documents", "DOCUMENTS"),
                ("chunks", "INDEXED CHUNKS"),
                ("kg_nodes", "CONCEPTS"),
                ("kg_edges", "LINKS"))):
            if i:
                divider = QFrame()
                divider.setObjectName("separator")
                divider.setFixedWidth(1)
                divider.setFixedHeight(34)
                sl.addSpacing(24)
                sl.addWidget(divider)
                sl.addSpacing(24)
            cell = QFrame()
            cell.setObjectName("statCell")
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(1)
            cap = QLabel(label)
            cap.setObjectName("statLabel")
            value = QLabel("0")
            value.setObjectName("statValue")
            cl.addWidget(cap)
            cl.addWidget(value)
            self._stat_values[key] = value
            sl.addWidget(cell, 1)
        root.addWidget(stats_card)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        # -- populated table -------------------------------------------
        table_wrap = QWidget()
        tw = QVBoxLayout(table_wrap)
        tw.setContentsMargins(0, 0, 0, 0)
        table_card = QFrame()
        table_card.setObjectName("tableCard")
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(6, 4, 6, 6)
        tl.setSpacing(0)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        title_header = self.table.horizontalHeaderItem(0)
        if title_header is not None:
            title_header.setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(False)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(62)
        self.table.setIconSize(QSize(34, 46))
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        header = self.table.horizontalHeader()
        header.setFixedHeight(42)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col,
                                        QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        self.table.itemDoubleClicked.connect(
            lambda item: self._emit_row(item.row()))
        self.table.itemActivated.connect(
            lambda item: self._emit_row(item.row()))
        self.table.itemSelectionChanged.connect(self._sync_delete_btn)
        tl.addWidget(self.table, 1)
        tw.addWidget(table_card, 1)
        self.stack.addWidget(table_wrap)

        # -- empty onboarding ------------------------------------------
        empty = QFrame()
        empty.setObjectName("emptyState")
        el = QVBoxLayout(empty)
        el.setContentsMargins(24, 24, 24, 24)
        el.setSpacing(10)
        el.addStretch(1)
        badge = QLabel("P")
        badge.setObjectName("brandMark")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(44, 44)
        hero_row = QHBoxLayout()
        hero_row.addStretch(1)
        hero_row.addWidget(badge)
        hero_row.addStretch(1)
        el.addLayout(hero_row)
        el.addSpacing(4)
        hero = QLabel("Bring your notes into focus.")
        hero.setObjectName("heroTitle")
        hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = QLabel("Import handwritten notes, PDFs or diagrams.\n"
                     "PageX reads them locally and answers with exact page citations.")
        sub.setObjectName("heroSub")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        self.empty_import = QPushButton("+  Import documents")
        self.empty_import.setProperty("primary", True)
        self.empty_import.setMinimumWidth(190)
        self.empty_import.setMinimumHeight(40)
        self.empty_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty_import.clicked.connect(self._pick_files)
        el.addWidget(hero)
        el.addWidget(sub)
        el.addSpacing(8)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.empty_import)
        row.addStretch(1)
        el.addLayout(row)
        el.addSpacing(8)
        features = QLabel("Handwriting  ·  Equations  ·  Diagrams  ·  Grounded answers")
        features.setObjectName("featurePill")
        features.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(features)
        self.empty_hint = QLabel("Drop files anywhere in this window, or choose a folder.")
        self.empty_hint.setObjectName("muted")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self.empty_hint)
        el.addStretch(1)
        self._empty_card = empty
        self.stack.addWidget(empty)

        # -- footer ----------------------------------------------------
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.watch_btn = QPushButton("Watch folder: off")
        self.watch_btn.setCheckable(True)
        self.watch_btn.setObjectName("ghostButton")
        self.watch_btn.setToolTip(
            "Auto-ingest new images/PDFs dropped into the watch folder")
        self.watch_btn.toggled.connect(self._toggle_watch)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("ghostButton")
        self.delete_btn.setProperty("danger", True)
        self.delete_btn.setEnabled(False)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.clicked.connect(self._delete_selected)
        self.hint = QLabel("")
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        footer.addWidget(self.watch_btn)
        footer.addWidget(self.hint, 1)
        footer.addWidget(self.delete_btn)
        root.addLayout(footer)

    # ------------------------------------------------------------------
    # presenter-driven rendering
    # ------------------------------------------------------------------
    def refresh_table(self, docs: list[dict], stats: dict | None = None) -> None:
        self.presenter.load(docs, stats)
        self._animate_entrance()

    def set_stats(self, stats: dict) -> None:
        self.presenter.load(self.presenter.docs, stats)

    def _render(self, _presenter=None) -> None:
        p = self.presenter
        docs = p.filtered_docs()
        self.table.setRowCount(len(docs))
        for row, doc in enumerate(docs):
            self._fill_row(row, doc)
        self.stack.setCurrentIndex(1 if p.is_empty else 0)
        self.subtitle.setText(p.subtitle)
        self.hint.setText(p.hint_text(len(docs)))
        empty = bool(p.is_empty)
        self._stats_card.setVisible(not empty)
        self.filter_edit.setVisible(not empty)
        self.refresh_btn.setVisible(not empty)
        self.delete_btn.setVisible(not empty)
        for key, label in self._stat_values.items():
            label.setText(str(int(p.stats.get(key, 0) or 0)))
        if p.selected:
            self._select_doc(p.selected)
        self._sync_delete_btn()

    def _animate_entrance(self) -> None:
        if self._entrance_done:
            return
        self._entrance_done = True
        stagger_in([self._empty_card], delay_ms=0)
        stagger_in(self._stat_cards, delay_ms=40)

    def _fill_row(self, row: int, doc: dict) -> None:
        doc_id = str(doc.get("doc_id", ""))
        title = str(doc.get("title") or "Untitled")
        pages = int(doc.get("actual_pages") or doc.get("n_pages") or 0)
        status = str(doc.get("status") or "ready")
        created = str(doc.get("created_at") or "")[:10]

        title_item = QTableWidgetItem(title)
        title_item.setData(Qt.ItemDataRole.UserRole, doc_id)
        title_item.setToolTip(f"{title}\n{path_of(doc)}")
        thumb = self._thumbnail(doc_id)
        if thumb is not None:
            title_item.setIcon(QIcon(thumb))
        self.table.setItem(row, 0, title_item)
        self.table.setItem(row, 1, _center(f"{pages}"))
        status_item = QTableWidgetItem(STATUS_LABELS.get(status, status.title()))
        status_item.setForeground(QBrush(QColor(_status_color(status))))
        self.table.setItem(row, 2, status_item)
        self.table.setItem(row, 3, _muted(created))

    @property
    def _docs(self) -> list[dict]:
        return self.presenter.docs

    def _apply_filter(self) -> None:
        """Compatibility shim: old LibraryView re-filtered synchronously."""
        self.presenter.set_filter(self.filter_edit.text())

    def _thumbnail(self, doc_id: str) -> QPixmap | None:
        path = None
        if self.service is not None:
            path = self.service.thumbnail(doc_id)
        if path is None:
            return None
        pix = QPixmap(str(path))
        if pix.isNull():
            return None
        return pix.scaled(34, 46, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)

    def update_doc_status(self, doc_id: str, status: str) -> None:
        """Update one status cell without rebuilding the table."""
        for doc in self.presenter.docs:
            if doc.get("doc_id") == doc_id:
                doc["status"] = status
                break
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.ItemDataRole.UserRole) == doc_id:
                status_item = self.table.item(row, 2)
                if status_item is not None:
                    status_item.setText(STATUS_LABELS.get(status, status.title()))
                    status_item.setForeground(
                        QBrush(QColor(_status_color(status))))
                break

    def selected_doc_id(self) -> str | None:
        row = self.table.currentRow()
        if row < 0 or row >= self.table.rowCount():
            return None
        item = self.table.item(row, 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _select_doc(self, doc_id: str) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.ItemDataRole.UserRole) == doc_id:
                self.table.blockSignals(True)
                self.table.selectRow(row)
                self.table.blockSignals(False)
                return

    # ------------------------------------------------------------------
    def _sync_delete_btn(self) -> None:
        self.delete_btn.setEnabled(bool(self.selected_doc_id()))

    def _on_select(self) -> None:
        doc_id = self.selected_doc_id()
        if doc_id:
            self.presenter.select(doc_id)
            self.docSelected.emit(doc_id)

    def _emit_row(self, row: int) -> None:
        item = self.table.item(row, 0)
        if item and item.data(Qt.ItemDataRole.UserRole):
            doc_id = str(item.data(Qt.ItemDataRole.UserRole))
            self.presenter.select(doc_id)
            self.docSelected.emit(doc_id)

    def _pick_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import documents", "",
            "Images and PDFs (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pdf);;"
            "All files (*)")
        if paths:
            self.ingestRequested.emit([Path(p) for p in paths])

    def ingest_folder(self, folder: str | Path) -> None:
        files = self.service.scan_folder(folder) if self.service else []
        if not files:
            QMessageBox.information(self, "PageX", f"No ingestible files in {folder}")
            return
        self.ingestRequested.emit(files)

    def _delete_selected(self) -> None:
        doc_id = self.selected_doc_id()
        if not doc_id:
            return
        doc = self.presenter.find(doc_id)
        answer = QMessageBox.question(
            self, "Delete document",
            f'Delete "{doc.get("title", doc_id)}" and its index?\n'
            "This removes the pages, blocks, embeddings and chat sources.")
        if answer == QMessageBox.StandardButton.Yes:
            self.docDeleted.emit(doc_id)

    def _toggle_watch(self, on: bool) -> None:
        self._watch_on = on
        self.watch_btn.setText("Watch folder: on" if on else "Watch folder: off")
        self.watchToggled.emit(on)

    @property
    def watch_enabled(self) -> bool:
        return self._watch_on

    def set_busy(self, busy: bool) -> None:
        self.presenter.set_busy(busy)
        self.ingest_btn.setEnabled(not busy)
        self.empty_import.setEnabled(not busy)
        if busy:
            self.hint.setText("Importing… pages appear as they are read; "
                              "you can keep using the library.")


def _center(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


def _muted(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setForeground(QBrush(QColor(theme.muted())))
    return item


def _status_color(status: str) -> str:
    if status in ("ready",):
        return theme.success()
    if status in ("error",):
        return theme.danger()
    if status in ("indexing", "importing", "queued", "pending"):
        return theme.accent()
    if status in ("enriching", "paused"):
        return theme.muted()
    return theme.ink()


def path_of(doc: dict) -> str:
    return str(doc.get("source_path") or "")
