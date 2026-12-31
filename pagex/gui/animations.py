"""Small, dependency-free Qt animations for calm AI feedback.

Everything here is a lightweight ``QWidget`` powered by a single 60 fps
``QTimer`` (no external GIFs, no heavy QML): a circular spinner, bouncing
typing dots, a pulsing status pill, and a fade-in helper.  They are safe
offscreen and cheap enough for a 4-core laptop.
"""
from __future__ import annotations

import math
import time

from PyQt6.QtCore import QRectF, Qt, QTimer, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (QFrame, QGraphicsOpacityEffect, QHBoxLayout,
                             QLabel, QSizePolicy, QVBoxLayout, QWidget)

from . import theme


class Spinner(QWidget):
    """Smooth rotating arc (indeterminate progress)."""

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self._size = int(size)
        self.setFixedSize(self._size, self._size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(16)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def hideEvent(self, event):                      # noqa: N802 - Qt API
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event):                      # noqa: N802 - Qt API
        if self.isVisible():
            self._timer.start()
        super().showEvent(event)

    def _tick(self) -> None:
        self._angle = (self._angle + 9) % 360
        self.update()

    def paintEvent(self, _event):                    # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen_width = max(2.0, self._size * 0.14)
        rect = QRectF(pen_width / 2 + 0.5, pen_width / 2 + 0.5,
                      self._size - pen_width - 1, self._size - pen_width - 1)
        track = QColor(theme.border())
        track.setAlpha(110)
        p.setPen(QPen(track, pen_width, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawEllipse(rect)
        p.setPen(QPen(QColor(theme.accent()), pen_width,
                      Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        # drawArc angles are in 1/16th degrees, counter-clockwise
        p.drawArc(rect, int((-self._angle) * 16), int(-240 * 16))
        p.end()


class TypingDots(QWidget):
    """Three gently bouncing dots - the classic 'thinking' affordance."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(38, 14)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(16)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def hideEvent(self, event):                      # noqa: N802 - Qt API
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event):                      # noqa: N802 - Qt API
        if self.isVisible():
            self._timer.start()
        super().showEvent(event)

    def _tick(self) -> None:
        self._phase = (self._phase + 0.16) % (2 * math.pi)
        self.update()

    def paintEvent(self, _event):                    # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(theme.accent())
        for i in range(3):
            dy = 3.0 * math.sin(self._phase + i * 0.9)
            alpha = 140 + int(105 * (0.5 + 0.5 * math.sin(
                self._phase + i * 0.9)))
            color.setAlpha(max(70, min(255, alpha)))
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(2 + i * 11, 4 + dy, 7, 7))
        p.end()


class ThinkingPill(QFrame):
    """Centered loading pill: spinner + stage text + live elapsed timer.

    Mirrors the MindMerge 'Regenerate response' capsule, but doubles as the
    AI stage readout ("Searching your library · 1.2s" -> "Writing answer").
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("thinkingPill")
        self.setSizePolicy(QSizePolicy.Policy.Maximum,
                           QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 5, 14, 5)
        lay.setSpacing(8)
        self.spinner = Spinner(16, self)
        self.label = QLabel("Thinking")
        self.label.setObjectName("thinkingLabel")
        self.dots = TypingDots(self)
        self.elapsed_label = QLabel("0.0s")
        self.elapsed_label.setObjectName("thinkingElapsed")
        lay.addWidget(self.spinner)
        lay.addWidget(self.label)
        lay.addWidget(self.dots)
        lay.addWidget(self.elapsed_label)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_elapsed)
        self._timer.setInterval(100)
        self._t0 = 0.0
        self._running = False

    def start(self, text: str = "Thinking") -> None:
        self._t0 = time.perf_counter()
        self._running = True
        self.label.setText(text)
        self.elapsed_label.setText("0.0s")
        self.spinner.start()
        self.dots.start()
        self._timer.start()
        self.adjustSize()
        self.show()

    def set_text(self, text: str) -> None:
        self.label.setText(text)
        if not self._running:
            self.start(text)
        else:
            self.adjustSize()

    def stop(self) -> None:
        self._running = False
        self._timer.stop()
        self.spinner.stop()
        self.dots.stop()
        self.hide()

    def hideEvent(self, event):                      # noqa: N802 - Qt API
        self.spinner.stop()
        self.dots.stop()
        self._timer.stop()
        super().hideEvent(event)

    def _update_elapsed(self) -> None:
        if self._running:
            self.elapsed_label.setText(f"{time.perf_counter() - self._t0:.1f}s")


class StatusDot(QFrame):
    """Small pulsing dot used in the sidebar status line."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self._on = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(1200)
        self.set_state("ok")

    def set_state(self, state: str) -> None:
        self._state = state or "ok"
        self.update()
        if self._state in ("ok", "busy"):
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self) -> None:
        self._on = not self._on
        self.update()

    def paintEvent(self, _event):                    # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(theme.accent() if self._state in ("ok", "busy")
                       else theme.danger())
        if self._state == "ok" and not self._on:
            color.setAlpha(110)
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(1, 1, 6, 6)
        p.end()


def fade_in(widget: QWidget, duration: int = 180) -> QPropertyAnimation | None:
    """Fade *widget* in smoothly; safe if effects are unavailable."""
    try:
        effect = QGraphicsOpacityEffect(widget)
        widget.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", widget)
        anim.setDuration(duration)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def _cleanup() -> None:
            try:
                widget.setGraphicsEffect(None)
            except Exception:
                pass

        anim.finished.connect(_cleanup)
        widget._fade_anim = anim  # type: ignore[attr-defined]
        anim.start()
        return anim
    except Exception:
        return None


def stagger_in(widgets, delay_ms: int = 45) -> None:
    """Fade a list of cards in one after another (dashboard entrance)."""
    for i, w in enumerate(widgets):
        QTimer.singleShot(i * delay_ms, lambda w=w: fade_in(w))
