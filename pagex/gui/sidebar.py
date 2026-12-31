"""Left navigation rail: wordmark, primary action, destinations and status.

Minimal, text-first navigation: a new-question button, Library / Ask / Import
destinations, the recent-document list and a compact local-status footer.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QAbstractItemView, QButtonGroup, QFrame,
                             QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QPushButton, QVBoxLayout,
                             QWidget)

from .animations import StatusDot


class Sidebar(QWidget):
    importRequested = pyqtSignal()
    newQuestionRequested = pyqtSignal()
    libraryRequested = pyqtSignal()
    askRequested = pyqtSignal()
    settingsRequested = pyqtSignal()
    themeRequested = pyqtSignal()
    docActivated = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(232)
        self._build()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 18, 16, 14)
        root.setSpacing(6)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        mark = QLabel("P")
        mark.setObjectName("brandMark")
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(32, 32)
        names = QVBoxLayout()
        names.setSpacing(0)
        name = QLabel("PageX")
        name.setObjectName("brand")
        sub = QLabel("PRIVATE DOCUMENT AI")
        sub.setObjectName("brandSub")
        names.addWidget(name)
        names.addWidget(sub)
        brand.addWidget(mark)
        brand.addLayout(names)
        brand.addStretch(1)
        root.addLayout(brand)
        root.addSpacing(12)

        self.new_btn = QPushButton("+  New question")
        self.new_btn.setProperty("primary", True)
        self.new_btn.setToolTip("Start a fresh conversation")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.clicked.connect(self.newQuestionRequested.emit)
        root.addWidget(self.new_btn)

        root.addSpacing(12)
        section = QLabel("WORKSPACE")
        section.setObjectName("navSection")
        root.addWidget(section)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.library_btn = self._nav_button("Library")
        self.ask_btn = self._nav_button("Ask PageX")
        self.library_btn.clicked.connect(self.libraryRequested.emit)
        self.ask_btn.clicked.connect(self.askRequested.emit)
        self.nav_group.addButton(self.library_btn)
        self.nav_group.addButton(self.ask_btn)
        root.addWidget(self.library_btn)
        root.addWidget(self.ask_btn)

        self.import_btn = QPushButton("Import files")
        self.import_btn.setObjectName("navButton")
        self.import_btn.setToolTip("Import images, PDFs or a folder (Ctrl+O)")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self.importRequested.emit)
        root.addWidget(self.import_btn)

        root.addSpacing(12)
        recent_head = QHBoxLayout()
        recent_head.setContentsMargins(10, 0, 4, 0)
        recent_label = QLabel("RECENT")
        recent_label.setObjectName("navSection")
        recent_label.setContentsMargins(0, 0, 0, 0)
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        recent_head.addWidget(recent_label)
        recent_head.addStretch(1)
        recent_head.addWidget(self.count_label)
        root.addLayout(recent_head)

        self.recent = QListWidget()
        self.recent.setObjectName("recentList")
        self.recent.setFrameShape(QFrame.Shape.NoFrame)
        self.recent.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.recent.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.recent.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent.itemClicked.connect(self._on_recent)
        root.addWidget(self.recent, 1)

        line = QFrame()
        line.setObjectName("separator")
        line.setFixedHeight(1)
        root.addWidget(line)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(4, 4, 4, 2)
        status_row.setSpacing(7)
        self.status_dot = StatusDot()
        self.status = QLabel("Ready")
        self.status.setObjectName("statusChip")
        self.status.setWordWrap(True)
        status_row.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignTop)
        status_row.addWidget(self.status, 1)
        root.addLayout(status_row)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 2, 0, 0)
        bottom.setSpacing(2)
        self.theme_btn = QPushButton("Light mode")
        self.theme_btn.setObjectName("ghostButton")
        self.theme_btn.setToolTip("Toggle light / dark theme")
        self.theme_btn.clicked.connect(self.themeRequested.emit)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("ghostButton")
        self.settings_btn.setToolTip("Runtime settings and model paths")
        self.settings_btn.clicked.connect(self.settingsRequested.emit)
        bottom.addWidget(self.theme_btn)
        bottom.addWidget(self.settings_btn)
        bottom.addStretch(1)
        root.addLayout(bottom)

    def _nav_button(self, text: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("navButton")
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    # ------------------------------------------------------------------
    def set_documents(self, docs: list[dict]) -> None:
        self.recent.clear()
        if not docs:
            empty = QListWidgetItem("No documents yet")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent.addItem(empty)
            self.count_label.setText("")
            return
        for doc in docs[:12]:
            title = str(doc.get("title") or "Untitled")
            pages = int(doc.get("actual_pages") or doc.get("n_pages") or 0)
            status = str(doc.get("status") or "")
            self.recent.addItem(self._recent_item(title, pages, status,
                                                   doc.get("doc_id")))
        self.count_label.setText(str(len(docs)) if docs else "")

    @staticmethod
    def _recent_item(title: str, pages: int, status: str, doc_id) -> QListWidgetItem:
        suffix = {"indexing": " · indexing", "enriching": " · enriching",
                  "paused": " · paused", "error": " · error",
                  "queued": " · queued", "pending": " · queued"}.get(status, "")
        label = title if len(title) <= 22 else title[:21].rstrip() + "…"
        item = QListWidgetItem(f"{label}{suffix}")
        item.setData(Qt.ItemDataRole.UserRole, doc_id)
        item.setToolTip(f"{title} · {pages} page(s) · {status or 'ready'}")
        return item

    def set_active(self, name: str | None) -> None:
        self.nav_group.setExclusive(False)
        self.library_btn.setChecked(name == "library")
        self.ask_btn.setChecked(name == "ask")
        self.nav_group.setExclusive(True)

    def set_status(self, text: str, *, error: bool = False) -> None:
        self.status.setText(text)
        low = text.strip().lower()
        state = "error" if error else ("ok" if low.startswith(
            ("ready", "idle", "offline")) else "")
        self.status.setProperty("state", state)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        try:
            self.status_dot.set_state("error" if error else "ok")
        except Exception:
            pass

    def set_busy(self, busy: bool) -> None:
        self.import_btn.setEnabled(not busy)
        self.import_btn.setText("Importing…" if busy else "Import files")

    def _on_recent(self, item: QListWidgetItem) -> None:
        doc_id = item.data(Qt.ItemDataRole.UserRole)
        if doc_id:
            self.docActivated.emit(str(doc_id))
