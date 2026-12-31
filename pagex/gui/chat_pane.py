"""Ask PageX - grounded answers and passage search in one focused surface.

The layout follows a modern answer engine: a quiet segmented mode switch,
a centered reading column with a clean transcript, a collapsible right rail
for sources and recent threads, and a rounded composer with a circular send
button.  State lives in :class:`ChatPresenter`; streaming tokens and stage
updates arrive through ``FnWorker`` signals so a slow CPU answer stays alive.
"""
from __future__ import annotations

import html
import logging
import re

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFrame,
                             QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QPlainTextEdit, QPushButton,
                             QStackedWidget, QTextBrowser,
                             QVBoxLayout, QWidget)

from ..presenters.chat import (MODE_ANSWER, MODE_FIND, ChatPresenter)
from ..services.chat import ChatService
from . import theme
from .animations import ThinkingPill

log = logging.getLogger(__name__)

__all__ = ["ChatPane", "ResultCard", "PromptEdit", "MODE_ANSWER", "MODE_FIND",
           "_highlight_snippet"]

READING_WIDTH = 860


class PromptEdit(QPlainTextEdit):
    """Composer with Enter-to-send and QLineEdit-compatible helpers."""

    returnPressed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("composerEdit")
        self.setPlaceholderText("Ask anything across your notes…")
        self.setFixedHeight(42)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.textChanged.connect(self._fit_height)

    def keyPressEvent(self, event):                 # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and \
                not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.returnPressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def text(self) -> str:                          # QLineEdit compatibility
        return self.toPlainText().strip()

    def setText(self, text: str) -> None:           # noqa: N802 - Qt API
        self.setPlainText(text or "")

    def _fit_height(self) -> None:
        lines = max(1, min(5, self.document().blockCount()))
        self.setFixedHeight(42 + (lines - 1) * 18)


class ResultCard(QFrame):
    """One passage hit: thumbnail, title/page, snippet and ranker badges."""

    activated = pyqtSignal(dict)

    def __init__(self, citation: dict, thumb: QPixmap | None = None,
                 parent=None):
        super().__init__(parent)
        self.citation = dict(citation)
        self.setObjectName("resultCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 12, 16, 12)
        lay.setSpacing(14)

        image = QLabel()
        image.setFixedSize(54, 70)
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if thumb is not None:
            image.setPixmap(thumb.scaled(54, 70,
                                         Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        else:
            image.setObjectName("thumbPlaceholder")
            image.setText("")
        lay.addWidget(image)

        text = QVBoxLayout()
        text.setSpacing(4)
        title = QLabel(f'{citation.get("title", "Untitled")} · '
                       f'p.{citation.get("page_no", "?")}')
        title.setObjectName("resultTitle")
        snippet = QLabel(_highlight_snippet(
            str(citation.get("snippet", "")), citation.get("query", "")))
        snippet.setWordWrap(True)
        snippet.setObjectName("muted")
        snippet.setTextFormat(Qt.TextFormat.RichText)
        meta = QLabel(
            f'{float(citation.get("score", 0) or 0):.3f} · '
            f'{citation.get("source", "hybrid")}')
        meta.setObjectName("resultMeta")
        text.addWidget(title)
        text.addWidget(snippet, 1)
        text.addWidget(meta)
        lay.addLayout(text, 1)

    def mouseReleaseEvent(self, event):              # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(dict(self.citation))
        super().mouseReleaseEvent(event)


class ChatPane(QWidget):
    """Grounded answer + passage search in one place."""

    citationActivated = pyqtSignal(dict)           # Citation.to_dict()
    askRequested = pyqtSignal(str, object, object)  # query, session_id, doc_ids
    searchRequested = pyqtSignal(str)              # query

    SUGGESTIONS = (
        "Summarise the key ideas",
        "List the important formulas",
        "Explain page 1 simply",
        "Make a revision checklist",
    )

    def __init__(self, store=None, parent=None, *, service=None,
                 presenter=None):
        super().__init__(parent)
        self.store = store
        self.service = service or (ChatService(store) if store is not None
                                   else None)
        self.presenter = presenter or ChatPresenter(self.service)
        self._mode = MODE_ANSWER
        self._last_citations: list[dict] = []
        self._last_answer = ""
        self._stream_timer = QTimer(self)
        self._stream_timer.setSingleShot(True)
        self._stream_timer.setInterval(45)
        self._stream_timer.timeout.connect(self._render_transcript)
        self._build()
        self._wire_presenter()
        self._apply_mode(self.presenter.mode)
        self._render_transcript()
        self._update_actions()
        self.refresh_history()

    # ------------------------------------------------------------------
    # compatibility properties
    # ------------------------------------------------------------------
    @property
    def session_id(self) -> str | None:
        return self.presenter.session_id

    @session_id.setter
    def session_id(self, value: str | None) -> None:
        self.presenter.session_id = value

    @property
    def _busy(self) -> bool:
        return bool(self.presenter.busy)

    @_busy.setter
    def _busy(self, value: bool) -> None:
        self.presenter.busy = bool(value)
        self._on_busy(bool(value))

    @property
    def _messages(self) -> list[tuple[str, str, bool]]:
        return self.presenter.messages

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # -- quiet top bar: mode switch + scope + new chat ---------------
        header = QHBoxLayout()
        header.setSpacing(10)
        modes = QFrame()
        modes.setObjectName("pillTrack")
        modes.setFixedHeight(38)
        ml = QHBoxLayout(modes)
        ml.setContentsMargins(3, 3, 3, 3)
        ml.setSpacing(2)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.answer_btn = self._mode_button("Answer", MODE_ANSWER, True)
        self.find_btn = self._mode_button("Find passages", MODE_FIND, False)
        ml.addWidget(self.answer_btn)
        ml.addWidget(self.find_btn)
        header.addWidget(modes)
        header.addStretch(1)
        self.scope_combo = QComboBox()
        self.scope_combo.setObjectName("scopeCombo")
        self.scope_combo.setMinimumWidth(172)
        self.scope_combo.setToolTip("Limit retrieval to one document")
        self.scope_combo.currentIndexChanged.connect(self._on_scope)
        self.new_btn = QPushButton("+  New")
        self.new_btn.setObjectName("chip")
        self.new_btn.setToolTip("Start a new conversation")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.clicked.connect(self.new_session)
        header.addWidget(self.scope_combo)
        header.addWidget(self.new_btn)
        root.addLayout(header)

        meta = QHBoxLayout()
        meta.setContentsMargins(4, 10, 4, 4)
        meta.setSpacing(8)
        self.session_label = QLabel("New conversation")
        self.session_label.setObjectName("muted")
        self.mode_hint = QLabel("")
        self.mode_hint.setObjectName("muted")
        self.mode_hint.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # answer actions (copy / regenerate) sit quietly on the right
        self.actions_row = QWidget()
        actions = QHBoxLayout(self.actions_row)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(2)
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setObjectName("actionButton")
        self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_btn.clicked.connect(self._copy_answer)
        self.regenerate_btn = QPushButton("Regenerate")
        self.regenerate_btn.setObjectName("actionButton")
        self.regenerate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.regenerate_btn.clicked.connect(self._regenerate)
        actions.addWidget(self.copy_btn)
        actions.addWidget(self.regenerate_btn)
        self.actions_row.hide()

        meta.addWidget(self.session_label)
        meta.addStretch(1)
        meta.addWidget(self.mode_hint)
        meta.addWidget(self.actions_row)
        root.addLayout(meta)

        # -- body: main reading column + collapsible right rail ---------
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        main_col = QWidget()
        mc = QVBoxLayout(main_col)
        mc.setContentsMargins(0, 0, 0, 0)
        mc.setSpacing(0)

        self.content_stack = QStackedWidget()
        mc.addWidget(self.content_stack, 1)

        # -- answer mode ------------------------------------------------
        answer_page = QWidget()
        al = QVBoxLayout(answer_page)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(0)

        self.answer_stack = QStackedWidget()
        al.addWidget(self.answer_stack, 1)

        # empty-state hero (vertically centered, quiet suggestion chips)
        self._empty_page = QWidget()
        el = QVBoxLayout(self._empty_page)
        el.setContentsMargins(0, 0, 0, 0)
        el.setSpacing(0)
        el.addStretch(1)
        kicker = QLabel("GROUNDED IN YOUR LIBRARY")
        kicker.setObjectName("heroKicker")
        kicker.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero = QLabel("Ask your documents anything.")
        hero.setObjectName("chatHeroTitle")
        hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = QLabel("Exact page citations. Nothing leaves this device.")
        sub.setObjectName("heroSub")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(kicker)
        el.addSpacing(12)
        el.addWidget(hero)
        el.addSpacing(8)
        el.addWidget(sub)
        el.addSpacing(24)

        self.chips_row = QWidget()
        chips = QHBoxLayout(self.chips_row)
        chips.setContentsMargins(0, 0, 0, 0)
        chips.setSpacing(8)
        chips.addStretch(1)
        for text in self.SUGGESTIONS:
            btn = QPushButton(text)
            btn.setObjectName("chip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(
                lambda _=False, q=text: self._use_suggestion(q))
            chips.addWidget(btn)
        chips.addStretch(1)
        el.addWidget(self.chips_row)
        el.addStretch(1)
        self.answer_stack.addWidget(self._empty_page)

        # transcript page (centered reading column)
        transcript_holder = QWidget()
        th = QHBoxLayout(transcript_holder)
        th.setContentsMargins(0, 4, 0, 0)
        th.setSpacing(0)
        self.transcript = QTextBrowser()
        self.transcript.setMaximumWidth(READING_WIDTH)
        self.transcript.setOpenExternalLinks(False)
        self.transcript.setFrameShape(QFrame.Shape.NoFrame)
        self.transcript.document().setDocumentMargin(0)
        self.transcript.document().setDefaultStyleSheet(
            "p{margin:8px 0;line-height:1.65}"
            "code,pre{font-family:monospace;background-color:rgba(127,127,127,0.12);"
            "padding:1px 4px;border-radius:4px}"
            "ul,ol{margin:6px 0 10px 20px}")
        th.addStretch(1)
        th.addWidget(self.transcript, 100)
        th.addStretch(1)
        self._transcript_page = transcript_holder
        self.answer_stack.addWidget(transcript_holder)
        self.content_stack.addWidget(answer_page)

        # -- find mode --------------------------------------------------
        find_page = QWidget()
        fl = QVBoxLayout(find_page)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(10)
        self.find_hint = QLabel(
            "Search every indexed page with vector + BM25 + graph.")
        self.find_hint.setObjectName("muted")
        self.find_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.results_list = QListWidget()
        self.results_list.setObjectName("resultList")
        self.results_list.setSpacing(8)
        self.results_list.setMaximumWidth(920)
        self.results_list.setFrameShape(QFrame.Shape.NoFrame)
        self.results_list.itemClicked.connect(self._on_result)
        self.results_list.itemActivated.connect(self._on_result)
        results_holder = QWidget()
        rh = QHBoxLayout(results_holder)
        rh.setContentsMargins(0, 0, 0, 0)
        rh.setSpacing(0)
        rh.addStretch(1)
        rh.addWidget(self.results_list, 100)
        rh.addStretch(1)
        fl.addWidget(self.find_hint)
        fl.addWidget(results_holder, 1)
        self.content_stack.addWidget(find_page)

        # -- animated AI status pill (centered above the composer) -------
        self.thinking_pill = ThinkingPill(self)
        self.thinking_pill.hide()
        mc.addSpacing(4)
        mc.addWidget(self.thinking_pill, 0, Qt.AlignmentFlag.AlignHCenter)
        mc.addSpacing(4)

        # -- composer ---------------------------------------------------
        comp_wrap = QWidget()
        ch = QHBoxLayout(comp_wrap)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(0)
        comp_col = QWidget()
        comp_col.setMaximumWidth(READING_WIDTH)
        clv = QVBoxLayout(comp_col)
        clv.setContentsMargins(0, 0, 0, 0)
        clv.setSpacing(4)
        composer = QFrame()
        composer.setObjectName("composer")
        cl = QVBoxLayout(composer)
        cl.setContentsMargins(12, 8, 10, 8)
        cl.setSpacing(0)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.input = PromptEdit()
        self.input.returnPressed.connect(self._ask)
        self.send_btn = QPushButton("↑")
        self.send_btn.setObjectName("sendButton")
        self.send_btn.setFixedSize(38, 38)
        self.send_btn.setToolTip("Send (Enter)")
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self._ask)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        cl.addLayout(row)
        clv.addWidget(composer)
        self.hint = QLabel(
            "Enter to send · Shift+Enter for a new line · grounded in your pages")
        self.hint.setObjectName("composerHint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        clv.addWidget(self.hint)
        ch.addStretch(1)
        ch.addWidget(comp_col, 100)
        ch.addStretch(1)
        mc.addWidget(comp_wrap)
        body.addWidget(main_col, 1)

        # right rail: sources + recent threads (hidden until a chat exists)
        right_rail = QWidget()
        self.right_rail = right_rail
        right_rail.setFixedWidth(286)
        rail = QVBoxLayout(right_rail)
        rail.setContentsMargins(24, 2, 4, 6)
        rail.setSpacing(4)

        sources_section = QWidget()
        sl = QVBoxLayout(sources_section)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(2)
        src_head = QLabel("SOURCES")
        src_head.setObjectName("railHeading")
        self.sources = QListWidget()
        self.sources.setObjectName("sourcesList")
        self.sources.setIconSize(QSize(28, 36))
        self.sources.setWordWrap(True)
        self.sources.setFrameShape(QFrame.Shape.NoFrame)
        self.sources.setMinimumHeight(112)
        self.sources.setMaximumHeight(216)
        self.sources.itemActivated.connect(self._on_source)
        self.sources.itemClicked.connect(self._on_source)
        sl.addWidget(src_head)
        sl.addWidget(self.sources)
        rail.addWidget(sources_section)

        rail.addSpacing(18)

        history_section = QWidget()
        hl = QVBoxLayout(history_section)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(2)
        hist_head = QLabel("RECENT CHATS")
        hist_head.setObjectName("railHeading")
        self.history_list = QListWidget()
        self.history_list.setObjectName("historyList")
        self.history_list.setFrameShape(QFrame.Shape.NoFrame)
        self.history_list.itemClicked.connect(self._on_history_item)
        hl.addWidget(hist_head)
        hl.addWidget(self.history_list, 1)
        rail.addWidget(history_section, 1)
        body.addWidget(right_rail)
        root.addLayout(body, 1)

    def _mode_button(self, text: str, mode: str, checked: bool) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("modeButton")
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda: self._set_mode(mode))
        self.mode_group.addButton(btn)
        return btn

    # ------------------------------------------------------------------
    # presenter event wiring
    # ------------------------------------------------------------------
    def _wire_presenter(self) -> None:
        p = self.presenter
        p.subscribe("message", lambda *_: self._render_transcript())
        p.subscribe("token", self._on_token)
        p.subscribe("stage", self._on_stage)
        p.subscribe("busy", self._on_busy)
        p.subscribe("answer", self._on_answer)
        p.subscribe("results", self._on_results)
        p.subscribe("error", self._on_error)
        p.subscribe("mode", self._apply_mode)
        p.subscribe("query", self._on_query)
        p.subscribe("session", self._on_session)
        p.subscribe("loaded", self._on_loaded)

    def _on_session(self, session_id: str) -> None:
        if session_id:
            self.session_label.setText("Conversation · grounded in your library")
        else:
            self.session_label.setText("New conversation")

    def _on_query(self, query: str) -> None:
        self.input.setText(query)

    def _on_stage(self, stage: str) -> None:
        if self.presenter.busy:
            self.thinking_pill.set_text(self.presenter.status_text)
        if stage == "searching":
            self.mode_hint.setText("Retrieving passages…")
        elif stage in ("generating", "model"):
            self.mode_hint.setText("Writing answer…" if stage == "generating"
                                   else "Loading model…")
        self._update_rail_visibility()

    def _on_token(self, _token: str) -> None:
        if not self.presenter.busy:
            return
        n = self.presenter.tokens_received
        self.thinking_pill.set_text(
            f"Writing answer · {n} token{'s' if n != 1 else ''}")
        if n == 1:
            self._render_transcript()
        elif not self._stream_timer.isActive():
            self._stream_timer.start()

    def _on_busy(self, busy: bool) -> None:
        self.send_btn.setEnabled(not busy)
        self.input.setEnabled(not busy)
        self.new_btn.setEnabled(not busy)
        self.scope_combo.setEnabled(not busy)
        self.answer_btn.setEnabled(not busy)
        self.find_btn.setEnabled(not busy)
        if busy:
            label = ("Searching passages" if self._mode == MODE_FIND
                     else self.presenter.stage_label or "Thinking")
            self.thinking_pill.start(label)
            self.chips_row.setVisible(False)
            self.actions_row.setVisible(False)
        else:
            self.thinking_pill.stop()
            self._update_actions()
            self._update_empty_controls()
            if self.isVisible():
                self.input.setFocus()
        self._sync_send_text()
        self._update_rail_visibility()

    def _sync_send_text(self) -> None:
        if self.presenter.busy:
            self.send_btn.setText("…")
            self.send_btn.setToolTip("Working …")
        elif self._mode == MODE_FIND:
            self.send_btn.setText("→")
            self.send_btn.setToolTip("Search (Enter)")
        else:
            self.send_btn.setText("↑")
            self.send_btn.setToolTip("Send (Enter)")

    def _on_answer(self, answer: str, citations: list[dict],
                   elapsed: float) -> None:
        self._apply_answer(answer, citations, elapsed)
        self.refresh_history()

    def _apply_answer(self, answer: str, citations: list[dict],
                      elapsed: float | None) -> None:
        self._last_answer = str(answer or "")
        self._last_citations = list(citations or [])
        self._populate_sources(self._last_citations)
        if self._last_citations:
            suffix = f" · {elapsed:.1f}s" if elapsed else ""
            self.session_label.setText(
                f"{len(self._last_citations)} source(s){suffix}")
        else:
            self.session_label.setText("No sources · answer withheld")
        self._render_transcript()
        self._update_actions()
        self._update_empty_controls()
        self.mode_hint.setText("")
        self._update_rail_visibility()

    def _on_results(self, result) -> None:
        self._set_mode(MODE_FIND)
        self._set_find_results(result)
        self.thinking_pill.stop()

    def _on_error(self, message: str) -> None:
        self._stream_timer.stop()
        self.thinking_pill.stop()
        self._render_transcript()
        self._update_actions()
        self._update_empty_controls()
        self.mode_hint.setText("Request failed")
        self._update_rail_visibility()

    def _on_loaded(self, _presenter) -> None:
        self._last_citations = list(self.presenter.citations or [])
        self._populate_sources(self._last_citations)
        self._last_answer = next(
            (text for who, text, raw in reversed(self.presenter.messages)
             if who == "pagex" and not raw), "")
        self._render_transcript()
        self._update_actions()
        self._update_empty_controls()
        if self.presenter.citations:
            self.session_label.setText(
                f"{len(self._last_citations)} source(s) · grounded")
        elif self.presenter.session_id:
            self.session_label.setText("Conversation")
        self._update_rail_visibility()

    def set_focus_input(self) -> None:
        self.input.setFocus()

    # ------------------------------------------------------------------
    # documents / scope / history
    # ------------------------------------------------------------------
    def set_documents(self, docs: list[dict]) -> None:
        current = self.scope_combo.currentData()
        self.scope_combo.blockSignals(True)
        self.scope_combo.clear()
        self.scope_combo.addItem("All documents", None)
        for doc in docs:
            self.scope_combo.addItem(str(doc.get("title") or "Untitled"),
                                     doc.get("doc_id"))
        if current:
            idx = self.scope_combo.findData(current)
            if idx >= 0:
                self.scope_combo.setCurrentIndex(idx)
        self.scope_combo.blockSignals(False)

    def set_scope(self, doc_id: str | None) -> None:
        idx = self.scope_combo.findData(doc_id)
        if idx >= 0:
            self.scope_combo.setCurrentIndex(idx)

    def scope_doc_ids(self) -> list[str]:
        doc_id = self.scope_combo.currentData()
        return [str(doc_id)] if doc_id else []

    def _on_scope(self, _index: int) -> None:
        doc_id = self.scope_combo.currentData()
        if doc_id:
            self.mode_hint.setText("Scoped to one document")
        else:
            self.mode_hint.setText("")

    def refresh_history(self) -> None:
        if not hasattr(self, "history_list"):
            return
        self.history_list.clear()
        sessions = self.service.sessions(limit=15) if self.service else []
        if not sessions:
            empty = QListWidgetItem("No conversations yet")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.history_list.addItem(empty)
            return
        for s in sessions:
            title = " ".join(str(s.get("title") or "Untitled conversation").split())
            if len(title) > 32:
                title = title[:29].rstrip() + "…"
            n = int(s.get("n_messages") or 0)
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, s.get("session_id"))
            item.setToolTip(
                f"{s.get('title') or 'Untitled conversation'} · {n} message(s) · "
                f"{s.get('created_at') or ''}")
            self.history_list.addItem(item)

    def _on_history_item(self, item: QListWidgetItem) -> None:
        session_id = item.data(Qt.ItemDataRole.UserRole)
        if not session_id or self.presenter.busy or not self.service:
            return
        history = self.service.history(str(session_id), limit=40)
        self._set_mode(MODE_ANSWER)
        self.presenter.load_session(str(session_id), history)

    # ------------------------------------------------------------------
    # modes / session
    # ------------------------------------------------------------------
    def _set_mode(self, mode: str) -> None:
        self.presenter.set_mode(mode)

    def _apply_mode(self, mode: str) -> None:
        self._mode = mode
        find = mode == MODE_FIND
        self.answer_btn.setChecked(not find)
        self.find_btn.setChecked(find)
        self.content_stack.setCurrentIndex(1 if find else 0)
        self.input.setPlaceholderText(
            "Search passages, equations, diagrams…" if find
            else "Ask anything across your notes…")
        self.hint.setText(
            "Enter to search · click a result to open the exact page."
            if find else
            "Enter to send · Shift+Enter for a new line · grounded in your pages")
        self.mode_hint.setText("Ranked passages" if find else "")
        if find:
            self.session_label.setText("Hybrid search · vector + BM25 + graph")
        else:
            p = self.presenter
            if p.busy:
                self.session_label.setText("Thinking")
            elif p.citations:
                self.session_label.setText(
                    f"{len(p.citations)} source(s) · grounded")
            elif p.session_id:
                self.session_label.setText("Conversation")
            else:
                self.session_label.setText("New conversation")
        self._sync_send_text()

    def set_find_mode(self, query: str | None = None) -> None:
        self._set_mode(MODE_FIND)
        if query is not None:
            self.input.setText(query)

    def _append(self, who: str, text: str, *, raw: bool = False) -> None:
        """Compatibility helper (old ChatPane kept messages on the widget)."""
        self.presenter.messages.append((who, text, raw))
        self._render_transcript()

    def new_session(self) -> None:
        self._stream_timer.stop()
        self.presenter.new_session()
        self._last_citations = []
        self._last_answer = ""
        self.sources.clear()
        self.results_list.clear()
        self._set_mode(MODE_ANSWER)
        self._show_empty_transcript()
        self._render_transcript()
        self._update_actions()
        self._update_empty_controls()
        self._update_rail_visibility()
        self.input.setFocus()

    def _ensure_session(self) -> str:
        return self.presenter.ensure_session()

    # ------------------------------------------------------------------
    # ask / search
    # ------------------------------------------------------------------
    def _ask(self) -> None:
        query = self.input.text().strip()
        if not query or self.presenter.busy:
            return
        self.input.clear()
        if self._mode == MODE_FIND:
            req = self.presenter.begin_search(query)
            if not req:
                return
            self.find_hint.setText(f'Searching for "{query}"…')
            self.searchRequested.emit(query)
            return
        req = self.presenter.begin_ask(query, self.scope_doc_ids())
        if not req:
            return
        self._last_answer = ""
        self.mode_hint.setText("")
        self.askRequested.emit(req["query"], req["session_id"],
                               req["doc_ids"])

    def _use_suggestion(self, text: str) -> None:
        self.input.setText(text)
        self.input.setFocus()

    def set_busy(self, busy: bool) -> None:
        self.presenter.busy = bool(busy)
        self._on_busy(bool(busy))

    def show_answer(self, answer: str, citations: list[dict],
                    elapsed_s: float | None = None) -> None:
        """Compatibility entry point when called outside the worker path."""
        self.presenter.busy = False
        self.presenter.stage = "done"
        msg = (answer or "(no answer)")
        if not self.presenter.messages or \
                self.presenter.messages[-1] != ("pagex", msg, False):
            self.presenter.messages.append(("pagex", msg, False))
        self.presenter.citations = list(citations or [])
        self.presenter.streaming_text = ""
        self._apply_answer(msg, list(citations or []), elapsed_s or 0.0)
        self._on_busy(False)

    def _populate_sources(self, citations: list[dict]) -> None:
        self.sources.clear()
        for c in citations:
            title = str(c.get("title", "Untitled"))
            if len(title) > 30:
                title = title[:27].rstrip() + "…"
            label = (f'{title}\n'
                     f'page {c.get("page_no", "?")} · {c.get("source", "hybrid")}')
            item = QListWidgetItem(label)
            thumb = self._citation_thumb(c)
            if thumb is not None:
                item.setIcon(QIcon(thumb))
            item.setData(Qt.ItemDataRole.UserRole, c)
            item.setSizeHint(QSize(0, 58))
            item.setToolTip(str(c.get("snippet", ""))[:400])
            self.sources.addItem(item)

    def _set_find_results(self, result) -> None:
        self.results_list.clear()
        citations = list(getattr(result, "citations", []) or [])
        query = str(getattr(result, "query", "") or "")
        if not citations:
            self.find_hint.setText(f'No passages found for "{query}".')
            self.session_label.setText("No passages found")
            return
        self.find_hint.setText(
            f'{len(citations)} passage(s) for "{query}" · click to open')
        self.session_label.setText(
            f"{len(citations)} passage(s) · hybrid search")
        for citation in citations:
            data = (citation.to_dict() if hasattr(citation, "to_dict")
                    else dict(citation))
            data.setdefault("query", query)
            snippet = str(data.get("snippet", ""))
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, data)
            item.setToolTip(snippet)
            item.setText(f'{data.get("title", "?")} · p.{data.get("page_no", "?")}')
            item.setSizeHint(QSize(0, 98))
            self.results_list.addItem(item)
            card = ResultCard(data, thumb=self._citation_thumb(data))
            card.activated.connect(self.citationActivated.emit)
            self.results_list.setItemWidget(item, card)

    def show_results(self, result) -> None:
        """Compatibility entry point: populate Find passages from SearchResult."""
        self.presenter.complete_search(result)

    def show_error(self, message: str) -> None:
        self.presenter.fail(message)

    # ------------------------------------------------------------------
    # transcript rendering
    # ------------------------------------------------------------------
    def _show_empty_transcript(self) -> None:
        if hasattr(self, "answer_stack"):
            self.answer_stack.setCurrentWidget(self._empty_page)

    def _render_transcript(self) -> None:
        if not hasattr(self, "transcript"):
            return
        p = self.presenter
        if not p.messages and not p.streaming_text:
            self.transcript.clear()
            self._show_empty_transcript()
            self._update_empty_controls()
            self._update_rail_visibility()
            return
        parts: list[str] = []
        for who, text, raw in p.messages:
            parts.append(self._message_html(who, text, raw))
        if p.streaming_text:
            parts.append(self._message_html("pagex", p.streaming_text, False,
                                            streaming=True))
        self.transcript.setHtml("".join(parts))
        if hasattr(self, "answer_stack"):
            self.answer_stack.setCurrentWidget(self._transcript_page)
        bar = self.transcript.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))
        self._update_empty_controls()
        self._update_rail_visibility()

    def _message_html(self, who: str, text: str, raw: bool = False,
                      *, streaming: bool = False) -> str:
        if raw:
            body = text
        elif who == "pagex":
            body = _markdown(text)
        else:
            body = html.escape(text).replace("\n", "<br>")
        if who == "you":
            return (
                f'<div style="margin-top:26px">'
                f'<div style="color:{theme.muted()};font-size:10px;'
                f'font-weight:700;letter-spacing:0.8px">you&gt;</div>'
                f'<div style="color:{theme.ink()};font-size:20px;'
                f'font-weight:800;line-height:1.35;margin:6px 0 18px 0">'
                f'{body}</div>'
                f'<div style="border-top:1px solid {theme.border()};'
                f'margin:0 0 18px 0"></div></div>')
        cursor = (f'<span style="color:{theme.accent()};font-weight:700">▍</span>'
                  if streaming else "")
        is_error = raw and str(text or "").lower().startswith("error:")
        body_color = theme.danger() if is_error else theme.ink()
        return (
            f'<div style="margin-top:4px">'
            f'<div style="color:{body_color};font-size:15px;'
            f'line-height:1.7;margin:0 0 12px 0">'
            f'{body}{cursor}</div></div>')

    def refresh_theme(self) -> None:
        self._render_transcript()
        self._populate_sources(self._last_citations)

    def _update_empty_controls(self) -> None:
        if not hasattr(self, "chips_row"):
            return
        empty = (not self.presenter.messages
                 and not self.presenter.streaming_text
                 and not self.presenter.busy)
        self.chips_row.setVisible(empty and self._mode == MODE_ANSWER)

    def _update_actions(self) -> None:
        if not hasattr(self, "actions_row"):
            return
        p = self.presenter
        last = p.messages[-1] if p.messages else None
        visible = bool(last and last[0] == "pagex" and not last[2]
                       and not p.busy)
        self.actions_row.setVisible(visible)

    def _update_rail_visibility(self) -> None:
        if not hasattr(self, "right_rail"):
            return
        p = self.presenter
        visible = bool(p.messages or p.streaming_text or p.busy
                       or p.citations)
        self.right_rail.setVisible(visible)

    def _copy_answer(self) -> None:
        text = self._last_answer
        if not text:
            return
        try:
            QApplication.clipboard().setText(text)
            self.copy_btn.setText("Copied")
            QTimer.singleShot(1400, lambda: self.copy_btn.setText("Copy"))
        except Exception:
            pass

    def _regenerate(self) -> None:
        p = self.presenter
        if p.busy:
            return
        last = next((text for who, text, _raw in reversed(p.messages)
                     if who == "you"), "")
        if not last:
            return
        p.busy = True
        p.error = ""
        p.elapsed = 0.0
        p.streaming_text = ""
        p.tokens_received = 0
        p.stage = "thinking"
        self._last_answer = ""
        p.emit("busy", True)
        p.emit("stage", p.stage)
        p.emit("changed", p)
        self.askRequested.emit(last, p.ensure_session(), self.scope_doc_ids())

    # ------------------------------------------------------------------
    # citations
    # ------------------------------------------------------------------
    def _on_source(self, item: QListWidgetItem) -> None:
        citation = item.data(Qt.ItemDataRole.UserRole)
        if citation:
            self.citationActivated.emit(dict(citation))

    def _on_result(self, item: QListWidgetItem) -> None:
        citation = item.data(Qt.ItemDataRole.UserRole)
        if citation:
            self.citationActivated.emit(dict(citation))

    def _citation_thumb(self, citation: dict) -> QPixmap | None:
        path = None
        if self.service is not None:
            try:
                path = self.service.citation_thumbnail(citation)
            except Exception:
                path = None
        if path is None:
            return None
        pix = QPixmap(str(path))
        if pix.isNull():
            return None
        return pix.scaled(28, 36, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)


# ---------------------------------------------------------------------------
# tiny markdown -> HTML (no dependency; safe because input is escaped first)
# ---------------------------------------------------------------------------
def _markdown(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\$\$(.+?)\$\$", r"<code>\1</code>", escaped,
                     flags=re.DOTALL)
    escaped = re.sub(r"\$(.+?)\$", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"(?m)^#{1,4}\s*(.+)$", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?m)^[-*]\s+(.+)$", r"• \1", escaped)
    escaped = re.sub(r"\[doc:([^\]]+)\]",
                     rf'<span style="color:{theme.accent()}">[doc:\1]</span>',
                     escaped)
    return escaped.replace("\n", "<br>")


def _highlight_snippet(snippet: str, query: str) -> str:
    """Escape a snippet, then highlight whole query words without breaking HTML."""
    text = re.sub(r"\s+", " ", snippet).strip()
    if len(text) > 240:
        text = text[:237].rstrip() + "…"
    terms = list(dict.fromkeys(
        t for t in re.findall(r"[A-Za-z0-9_]{3,}", query or "")))[:6]
    if not terms:
        return html.escape(text)
    pattern = re.compile("(" + "|".join(re.escape(t) for t in terms) + ")",
                         re.IGNORECASE)
    chunks: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        chunks.append(html.escape(text[cursor:match.start()]))
        chunks.append(
            f'<span style="background:{theme.accent_soft()};'
            f'color:{theme.ink()};font-weight:700">'
            f'{html.escape(match.group(0))}</span>')
        cursor = match.end()
    chunks.append(html.escape(text[cursor:]))
    return "".join(chunks)
