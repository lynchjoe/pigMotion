"""Shared small widgets: stepper, cards, labels, segmented control."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from . import theme

__all__ = ["Stepper", "card", "label", "hline", "Segmented", "button", "ElidedLabel", "NoWheelSpinBox",
           "confirm", "scroll_column"]


def confirm(parent, title: str, text: str, yes: str, no: str = "Cancel") -> bool:
    """Modal question with verb buttons. Tests replace this module attribute to answer automatically."""
    box = QMessageBox(QMessageBox.Question, title, text, QMessageBox.NoButton, parent)
    yb = box.addButton(yes, QMessageBox.AcceptRole)
    nb = box.addButton(no, QMessageBox.RejectRole)
    box.setDefaultButton(nb)
    box.exec()
    return box.clickedButton() is yb


class ElidedLabel(QLabel):
    """Single-line label that middle-elides to its width; the full text is the tooltip."""

    def __init__(self, text: str = "", role: str | None = None, parent=None):
        super().__init__(parent)
        if role:
            self.setProperty("role", role)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(40)
        self.set_text(text)

    def set_text(self, text: str, tip: str | None = None) -> None:
        self._full = text
        self.setToolTip(tip if tip is not None else text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def setText(self, text: str) -> None:  # noqa: N802 - keep QLabel API
        self.set_text(text)

    def _elide(self) -> None:
        super().setText(self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, max(10, self.width())))

    def resizeEvent(self, e) -> None:
        self._elide()
        super().resizeEvent(e)


class NoWheelSpinBox(QSpinBox):
    """Spin box that ignores the wheel unless focused and never takes focus from a wheel/scroll."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e) -> None:
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


def scroll_column(widget: QWidget, width: int) -> QScrollArea:
    """Fixed-width side column that scrolls instead of clipping on small windows."""
    sa = QScrollArea()
    sa.setWidget(widget)
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setFixedWidth(width)
    sa.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    widget.setMaximumWidth(width - 12)   # leave room for the vertical scrollbar; never overflow sideways
    widget.setObjectName("scrollcol")
    widget.setStyleSheet("#scrollcol { background: transparent; }")
    sa.viewport().setAutoFillBackground(False)
    return sa


def label(text: str = "", role: str | None = None, wrap: bool = False, parent=None) -> QLabel:
    l = QLabel(text, parent)
    if role:
        l.setProperty("role", role)
    l.setWordWrap(wrap)
    return l


def button(text: str, accent: bool = False, big: bool = False, tip: str = "", flat: bool = False) -> QPushButton:
    b = QPushButton(text)
    if accent:
        b.setProperty("accent", True)
    if big:
        b.setProperty("big", True)
    if flat:
        b.setProperty("flat", True)
        b.setCursor(Qt.PointingHandCursor)
    if tip:
        b.setToolTip(tip)
    return b


def hline() -> QFrame:
    f = QFrame()
    f.setProperty("hline", True)
    return f


def card(title: str | None = None, margins: int = 14, spacing: int = 8) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setProperty("card", True)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(margins, margins - 2, margins, margins)
    lay.setSpacing(spacing)
    if title:
        lay.addWidget(label(title, "h2"))
    return f, lay


class Segmented(QWidget):
    """Exclusive row of buttons; changed(key)."""
    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], parent=None, vertical: bool = False):
        super().__init__(parent)
        lay = QVBoxLayout(self) if vertical else QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4 if vertical else 0)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for j, (key, text) in enumerate(options):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            if not vertical:
                b.setProperty("segment", "left" if j == 0 else "right" if j == len(options) - 1 else "mid")
            self.group.addButton(b)
            self.buttons[key] = b
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            lay.addWidget(b)

    def set_value(self, key: str | None) -> None:
        self.group.setExclusive(False)
        for k, b in self.buttons.items():
            b.setChecked(k == key)
        self.group.setExclusive(True)

    def value(self) -> str | None:
        for k, b in self.buttons.items():
            if b.isChecked():
                return k
        return None


class Stepper(QWidget):
    """Numbered workflow steps; clicking a reachable step emits stepClicked(index)."""
    stepClicked = Signal(int)

    def __init__(self, titles: list[str], parent=None):
        super().__init__(parent)
        self.titles = titles
        self.current = 0
        self.reachable = [True] * len(titles)
        self.done = [False] * len(titles)
        self.reasons = [""] * len(titles)
        self.anytime = [False] * len(titles)
        self._hover = -1
        self.setMouseTracking(True)
        self.setFixedHeight(52)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        theme.manager().changed.connect(self.update)

    def sizeHint(self):
        return QSize(900, 52)

    def set_titles(self, titles: list[str]) -> None:
        """Another workflow's steps; set_state must follow."""
        n = len(titles)
        self.titles, self.current, self._hover = list(titles), 0, -1
        self.reachable, self.done, self.reasons, self.anytime = [True] * n, [False] * n, [""] * n, [False] * n
        self.update()

    def set_state(self, current: int, reachable: list[bool], done: list[bool], reasons: list[str],
                  anytime: list[bool] | None = None) -> None:
        self.current, self.reachable, self.done, self.reasons = current, reachable, done, reasons
        self.anytime = anytime or [False] * len(self.titles)
        self.update()

    def _rects(self) -> list[QRectF]:
        n = len(self.titles)
        f = theme.ui_font(13, bold=True)
        fm = QFontMetricsF(f)
        widths = [32 + fm.horizontalAdvance(t) + 14 for t in self.titles]
        gap = max(16.0, (self.width() - 16 - sum(widths)) / max(n - 1, 1))
        gap = min(gap, 56.0)
        total = sum(widths) + gap * (n - 1)
        x = max(8.0, (self.width() - total) / 2)
        out = []
        for w in widths:
            out.append(QRectF(x, 8, w, self.height() - 16))
            x += w + gap
        return out

    def _at(self, pos: QPointF) -> int:
        for j, r in enumerate(self._rects()):
            if r.adjusted(-4, -4, 4, 4).contains(pos):
                return j
        return -1

    def mouseMoveEvent(self, e) -> None:
        j = self._at(e.position())
        if j != self._hover:
            self._hover = j
            ok = j >= 0 and self.reachable[j]
            self.setCursor(Qt.PointingHandCursor if ok else Qt.ArrowCursor)
            tip = "" if j < 0 else (f"Locked: {self.reasons[j]}" if not ok else
                                    ("Can be done any time (needed before export)" if self.anytime[j] else ""))
            self.setToolTip(tip)
            self.update()

    def leaveEvent(self, e) -> None:
        self._hover = -1
        self.update()

    def mousePressEvent(self, e) -> None:
        j = self._at(e.position())
        if j >= 0 and self.reachable[j]:
            self.stepClicked.emit(j)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        rects = self._rects()
        acc = QColor(t["accent"])
        # connectors
        for j in range(len(rects) - 1):
            a, b = rects[j], rects[j + 1]
            p.setPen(QPen(acc if self.done[j] else QColor(t["border_strong"]), 1.5))
            p.drawLine(QPointF(a.right() + 6, a.center().y()), QPointF(b.left() - 6, b.center().y()))
        bold = theme.ui_font(13, bold=True)
        num = theme.ui_font(12, bold=True)
        for j, (r, title) in enumerate(zip(rects, self.titles)):
            cur, done, reach = j == self.current, self.done[j], self.reachable[j]
            if cur or j == self._hover and reach:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(t["accent_soft"] if cur else t["surface_alt"]))
                p.drawRoundedRect(r.adjusted(-6, 0, 6, 0), r.height() / 2, r.height() / 2)
            c = QPointF(r.left() + 12, r.center().y())
            if cur or done:
                p.setPen(Qt.NoPen)
                p.setBrush(acc)
            else:
                dashed = self.anytime[j] and reach
                p.setPen(QPen(QColor(t["accent"] if dashed else (t["border_strong"] if reach else t["border"])), 1.5,
                              Qt.DashLine if dashed else Qt.SolidLine))
                p.setBrush(QColor(t["surface"]))
            p.drawEllipse(c, 11, 11)
            if done and not cur:
                p.setPen(QPen(QColor(t["on_accent"]), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(QPolygonF([QPointF(c.x() - 5, c.y()), QPointF(c.x() - 1.5, c.y() + 3.5), QPointF(c.x() + 5, c.y() - 4)]))
            else:
                p.setFont(num)
                p.setPen(QColor(t["on_accent"] if cur else (t["muted"] if reach else t["faint"])))
                p.drawText(QRectF(c.x() - 11, c.y() - 11, 22, 22), Qt.AlignCenter, str(j + 1))
            p.setFont(bold)
            p.setPen(QColor(t["text"] if (cur or reach) else t["faint"]))
            p.drawText(QRectF(r.left() + 30, r.top(), r.width() - 30, r.height()), Qt.AlignLeft | Qt.AlignVCenter, title)
        p.end()
