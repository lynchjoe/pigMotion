"""Filmstrip scrub timeline (one video) and the aligned multi-video track stack."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QScrollBar, QSizePolicy, QToolTip, QWidget

from . import theme

__all__ = ["ScrubTimeline", "TrackStack", "StackRow", "FrameTrack", "SkinTrack", "nice_step"]


def nice_step(span: float, target: int) -> float:
    """1/2/5 x 10^n step giving about `target` intervals over span."""
    if span <= 0:
        return 1.0
    raw = span / max(target, 1)
    e = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * e:
            return m * e
    return 10 * e


def _tiles(p: QPainter, thumbs: list[QImage], rect: QRectF, frame_at) -> None:
    """Tile thumbnails across rect; frame_at(x_center) -> frame index (clamped by caller)."""
    if not thumbs:
        return
    t0 = thumbs[0]
    tw = max(8.0, rect.height() * t0.width() / max(1, t0.height()))
    p.save()
    p.setClipRect(rect, Qt.IntersectClip)    # keep the caller's clip (rounded strip, scrolled area)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)
    x = rect.left()
    while x < rect.right():
        f = frame_at(x + tw / 2)
        f = min(max(int(f), 0), len(thumbs) - 1)
        p.drawImage(QRectF(x, rect.top(), tw, rect.height()), thumbs[f])
        x += tw
    p.restore()


def _vline(p: QPainter, x: float, y0: float, y1: float, color: QColor, width: float = 2.0, dashed=False) -> None:
    p.save()
    p.setPen(QPen(QColor(0, 0, 0, 170), width + 2.5))
    p.drawLine(QPointF(x, y0), QPointF(x, y1))
    p.setPen(QPen(color, width, Qt.DashLine if dashed else Qt.SolidLine))
    p.drawLine(QPointF(x, y0), QPointF(x, y1))
    p.restore()


class ScrubTimeline(QWidget):
    """Thumbnail filmstrip with a time ruler, playhead and start/end markers. Click or drag to scrub."""
    scrubbed = Signal(int)
    RULER = 20
    PAD = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(72)
        self.setMaximumHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.thumbs: list[QImage] = []
        self.n = 0
        self.fps = 30.0
        self.pos = 0
        self.start: int | None = None
        self.end: int | None = None
        self.used: tuple[int, int] | None = None   # inclusive frame range kept after cropping
        self._hover: int | None = None
        self._drag = False
        theme.manager().changed.connect(self.update)

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(600, 84)

    def set_video(self, thumbs: list[QImage], n: int, fps: float) -> None:
        self.thumbs, self.n, self.fps = thumbs, n, fps or 30.0
        self.update()

    def set_pos(self, i: int) -> None:
        self.pos = i
        self.update()

    def set_markers(self, start: int | None, end: int | None, used: tuple[int, int] | None) -> None:
        self.start, self.end, self.used = start, end, used
        self.update()

    def _strip(self) -> QRectF:
        return QRectF(self.PAD, self.RULER + 2, self.width() - 2 * self.PAD, self.height() - self.RULER - 8)

    def x_of(self, f: float) -> float:
        r = self._strip()
        return r.left() + (f + 0.5) / max(self.n, 1) * r.width()

    def frame_at(self, x: float) -> int:
        r = self._strip()
        return min(max(int((x - r.left()) / max(r.width(), 1) * self.n), 0), max(self.n - 1, 0))

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.n:
            self._drag = True
            self.scrubbed.emit(self.frame_at(e.position().x()))

    def mouseMoveEvent(self, e) -> None:
        if not self.n:
            return
        f = self.frame_at(e.position().x())
        if self._drag:
            self.scrubbed.emit(f)
        self._hover = f
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        self._drag = False

    def leaveEvent(self, e) -> None:
        self._hover = None
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self._strip()
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("track_bg"))
        p.drawRoundedRect(r, 5, 5)
        if not self.n:
            p.end()
            return
        clip = QPainterPath()
        clip.addRoundedRect(r, 5, 5)
        p.save()
        p.setClipPath(clip)
        _tiles(p, self.thumbs, r, self.frame_at)
        shade = theme.shade()
        lo, hi = (self.used if self.used else
                  (self.start, self.end if self.end is not None else None) if self.start is not None else (None, None))
        if lo is not None:
            p.fillRect(QRectF(r.left(), r.top(), self.x_of(lo - 0.5) - r.left(), r.height()), shade)
        if hi is not None:
            x = self.x_of(hi + 0.5)
            p.fillRect(QRectF(x, r.top(), r.right() - x, r.height()), shade)
        p.restore()
        # ruler: seconds
        t = theme.tokens()
        p.setFont(theme.ui_font(11))
        dur = self.n / self.fps
        step = nice_step(dur, max(2, int(r.width() / 90)))
        k = 0.0
        while k <= dur + 1e-9:
            x = self.x_of(k * self.fps - 0.5)
            p.setPen(QColor(t["axis"]))
            p.drawLine(QPointF(x, self.RULER - 5), QPointF(x, self.RULER))
            p.setPen(QColor(t["muted"]))
            p.drawText(QPointF(x + 3, self.RULER - 7), f"{k:g} s")
            k += step
        acc = theme.color("accent")
        if self.start is not None:
            _vline(p, self.x_of(self.start - 0.5), r.top() - 3, r.bottom() + 3, QColor(theme.OVERLAY["mark"]), 2.5)
        if self.end is not None:
            _vline(p, self.x_of(self.end + 0.5), r.top() - 3, r.bottom() + 3, QColor(theme.OVERLAY["mark"]), 2.5, dashed=True)
        if self.used is not None:
            p.setPen(QPen(acc, 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(self.x_of(self.used[0] - 0.5), r.top() + 1, self.x_of(self.used[1] + 0.5) - self.x_of(self.used[0] - 0.5), r.height() - 2))
        if self._hover is not None and not self._drag:
            x = self.x_of(self._hover)
            p.setPen(QPen(QColor(255, 255, 255, 110), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        # playhead
        x = self.x_of(self.pos)
        _vline(p, x, r.top() - 2, r.bottom() + 2, QColor("white"), 2.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["text"]))
        p.drawPolygon(QPolygonF([QPointF(x - 6, self.RULER - 8), QPointF(x + 6, self.RULER - 8), QPointF(x, self.RULER + 1)]))
        p.end()


@dataclass
class StackRow:
    index: int
    label: str
    name: str
    thumbs: list = field(default_factory=list)
    n: int = 0
    start: int = 0
    end: int | None = None
    current: bool = False
    limiting: bool = False


class TrackStack(QWidget):
    """One row per marked video, slid horizontally so every start frame lines up on one vertical line.

    The time ruler is pinned; rows shrink to MIN_ROW and then scroll vertically.
    """
    rowClicked = Signal(int)
    LABEL_W = 156
    RULER = 24
    MIN_ROW = 14
    MAX_ROW = 30
    GAP = 4
    SB_W = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(self.RULER + 8 + 4 * (self.MIN_ROW + self.GAP))
        self.rows: list[StackRow] = []
        self.total = 0
        self.L: int | None = None          # common length -> shade outside [start, start+L)
        self.fps = 30.0
        self.pending_text = ""
        self.show_ends = False
        self.limit_word = "limiting"       # row tag for limiting_videos ("longest" with end frames)
        self._hover: int | None = None
        self.sb = QScrollBar(Qt.Vertical, self)
        self.sb.valueChanged.connect(self.update)
        self.sb.hide()
        theme.manager().changed.connect(self.update)

    def set_rows(self, rows: list[StackRow], total: int, L: int | None, fps: float, pending_text: str = "",
                 show_ends: bool = False, limit_word: str = "limiting") -> None:
        self.rows, self.total, self.L, self.fps = rows, total, L, fps or 30.0
        self.pending_text, self.show_ends, self.limit_word = pending_text, show_ends, limit_word
        self._layout_scroll()
        cur = [j for j, r in enumerate(rows) if r.current]
        if cur:
            self.ensure_visible(cur[0])
        elif len(rows) < total:          # the video being marked is pending: show the placeholder slot
            self.ensure_visible(len(rows))
        self.update()

    # geometry
    def _area(self) -> QRectF:
        return QRectF(0, self.RULER + 4, self.width(), max(1, self.height() - self.RULER - 6))

    def _row_h(self) -> float:
        slots = max(self.total, 1)
        return min(float(self.MAX_ROW), max(float(self.MIN_ROW), self._area().height() / slots - self.GAP))

    def content_height(self) -> float:
        return max(self.total, 1) * (self._row_h() + self.GAP)

    def scrollable(self) -> bool:
        return self.content_height() > self._area().height() + 0.5

    def _layout_scroll(self) -> None:
        a = self._area()
        over = int(math.ceil(self.content_height() - a.height()))
        self.sb.setVisible(over > 0)
        self.sb.setRange(0, max(0, over))
        self.sb.setPageStep(int(a.height()))
        self.sb.setSingleStep(int(self._row_h() + self.GAP))
        self.sb.setGeometry(int(self.width() - self.SB_W), int(a.top()), self.SB_W, int(a.height()))

    def resizeEvent(self, e) -> None:
        self._layout_scroll()
        super().resizeEvent(e)

    def ensure_visible(self, j: int) -> None:
        if not self.sb.isVisible():
            return
        h = self._row_h() + self.GAP
        top, a = j * h, self._area().height()
        v = self.sb.value()
        if top < v:
            self.sb.setValue(int(top))
        elif top + h > v + a:
            self.sb.setValue(int(top + h - a))

    def _row_rect(self, j: int) -> QRectF:
        h = self._row_h()
        return QRectF(0, self._area().top() + j * (h + self.GAP) - self.sb.value(), self.width(), h)

    def _xmap(self):
        pre = max((r.start for r in self.rows), default=0)
        post = max((r.n - r.start for r in self.rows), default=1)
        x0 = self.LABEL_W + 12
        w = max(10.0, self.width() - x0 - 14 - (self.SB_W if self.sb.isVisible() else 0))
        ppf = w / max(pre + post, 1)
        return x0 + pre * ppf, ppf

    def _row_at(self, y: float) -> int | None:
        if y < self._area().top():
            return None
        for j in range(len(self.rows)):
            if self._row_rect(j).contains(QPointF(10, y)):
                return j
        return None

    def wheelEvent(self, e) -> None:
        if self.sb.isVisible():
            self.sb.setValue(self.sb.value() - e.angleDelta().y() // 2)
            e.accept()
        else:
            e.ignore()

    def mouseMoveEvent(self, e) -> None:
        j = self._row_at(e.position().y())
        if j != self._hover:
            self._hover = j
            self.setCursor(Qt.PointingHandCursor if j is not None else Qt.ArrowCursor)
            self.update()
        if j is not None:
            r = self.rows[j]
            ax, ppf = self._xmap()
            f = r.start + int((e.position().x() - ax) // ppf)
            tip = f"{r.label}  {r.name}\nstart frame {r.start}" + (f", end frame {r.end}" if r.end is not None else "")
            if 0 <= f < r.n and e.position().x() > self.LABEL_W:
                tip += f"\nframe {f} (synced {f - r.start:+d})"
            QToolTip.showText(e.globalPosition().toPoint(), tip + "\nClick to re-pick", self)

    def leaveEvent(self, e) -> None:
        self._hover = None
        self.update()

    def mousePressEvent(self, e) -> None:
        j = self._row_at(e.position().y())
        if j is not None and e.button() == Qt.LeftButton:
            self.rowClicked.emit(self.rows[j].index)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        ax, ppf = self._xmap()
        area = self._area()
        # pinned ruler in synced seconds (0 = start frames)
        p.setFont(theme.ui_font(11))
        if self.rows:
            pre = max(r.start for r in self.rows)
            post = max(r.n - r.start for r in self.rows)
            step = nice_step((pre + post) / self.fps, max(2, int((self.width() - self.LABEL_W) / 90)))
            k = -math.floor(pre / self.fps / step) * step
            while k * self.fps <= post:
                x = ax + k * self.fps * ppf
                if x >= self.LABEL_W + 10:
                    p.setPen(QColor(t["axis"]))
                    p.drawLine(QPointF(x, self.RULER - 5), QPointF(x, self.RULER))
                    if abs(k) > 1e-9:
                        p.setPen(QColor(t["muted"]))
                        p.drawText(QPointF(x + 3, self.RULER - 7), f"{k:+g} s")
                k += step
        p.setPen(QColor(t["muted"]))
        p.drawText(QRectF(8, 0, self.LABEL_W, self.RULER - 4), Qt.AlignLeft | Qt.AlignVCenter, "Synced time")
        h = self._row_h()
        name_font = theme.ui_font(11 if h >= 18 else 10)
        lab_font = theme.ui_font(13 if h >= 24 else (12 if h >= 17 else 11), bold=True)
        shade = theme.shade()
        mark = QColor(theme.OVERLAY["mark"])
        p.save()
        p.setClipRect(area)
        for j, r in enumerate(self.rows):
            rr = self._row_rect(j)
            if rr.bottom() < area.top() or rr.top() > area.bottom():
                continue
            if r.current or j == self._hover:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(t["accent_soft"] if r.current else t["surface_alt"]))
                p.drawRoundedRect(QRectF(2, rr.top() - 2, self.width() - 4, rr.height() + 4), 6, 6)
            p.setPen(QColor(t["text"]))
            p.setFont(lab_font)
            p.drawText(QRectF(10, rr.top(), 56, rr.height()), Qt.AlignLeft | Qt.AlignVCenter, r.label)
            p.setFont(name_font)
            p.setPen(QColor(t["muted"]))
            sub = f"f{r.start}" + (f"–{r.end}" if self.show_ends and r.end is not None else "")
            if r.limiting:
                sub += f"  · {self.limit_word}"
            p.drawText(QRectF(66, rr.top(), self.LABEL_W - 66, rr.height()), Qt.AlignLeft | Qt.AlignVCenter, sub)
            sx0, sx1 = ax - r.start * ppf, ax + (r.n - r.start) * ppf
            strip = QRectF(sx0, rr.top(), sx1 - sx0, rr.height())
            clip = QPainterPath()
            clip.addRoundedRect(strip, 4, 4)
            p.save()
            p.setClipPath(clip, Qt.IntersectClip)
            p.fillRect(strip, QColor(t["track_bg"]))
            _tiles(p, r.thumbs, strip, lambda x, r=r: r.start + (x - ax) / ppf)
            hi = None
            kept = None if self.L is None else min(self.L, r.n - r.start)   # < L: file ends inside the crop
            if kept is not None:
                hi = ax + kept * ppf
            elif self.show_ends and r.end is not None:
                hi = ax + (r.end - r.start + 1) * ppf
            p.fillRect(QRectF(sx0, rr.top(), ax - sx0, rr.height()), shade)
            if hi is not None:
                p.fillRect(QRectF(hi, rr.top(), sx1 - hi, rr.height()), shade)
            p.restore()
            if kept is not None:
                p.setPen(QPen(theme.color("accent"), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(QRectF(ax, rr.top() + 1, kept * ppf, rr.height() - 2), 3, 3)
                if kept < self.L:                   # no data for the rest of the common window
                    p.setPen(QPen(QColor(t["border_strong"]), 1.2, Qt.DashLine))
                    p.drawRoundedRect(QRectF(ax + kept * ppf, rr.top() + 1, (self.L - kept) * ppf, rr.height() - 2),
                                      3, 3)
            if self.show_ends and r.end is not None:
                _vline(p, ax + (r.end - r.start + 1) * ppf, rr.top() - 1, rr.bottom() + 1, mark, 2.0, dashed=True)
        nrows = len(self.rows)
        if nrows < self.total:
            rr = self._row_rect(nrows)
            last = self._row_rect(self.total - 1)
            box = QRectF(8, rr.top(), self.width() - 16 - (self.SB_W if self.sb.isVisible() else 0),
                         last.bottom() - rr.top())
            p.setPen(QPen(QColor(t["border_strong"]), 1.2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor(t["muted"]))
            p.setFont(theme.ui_font(12))
            vis = box.intersected(area)
            if vis.height() >= 16:
                p.drawText(vis, Qt.AlignCenter, self.pending_text)
        p.restore()
        if self.rows:
            y1 = min(self._row_rect(nrows - 1).bottom() + 3, area.bottom())
            _vline(p, ax, self.RULER - 2, y1, mark, 2.0)
            f = theme.ui_font(11, bold=True)
            p.setFont(f)
            p.setPen(QColor(t["text"]))
            w = QFontMetricsF(f).horizontalAdvance("start")
            p.drawText(QPointF(ax - w - 5, self.RULER - 7), "start")
        p.end()


class FrameTrack(QWidget):
    """One video's slice frames 0..L-1 on the Click page: resolved state as a band, labels as markers.

    Clicks: full-height tick; hidden marks: short tick with an x cap ("not visible"); missing required
    frames: hollow tick; no data (file ended): hatched grey. Click a frame to go there.
    """
    frameClicked = Signal(int)
    H = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(self.H)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.states: list = []          # Session.resolved_states(i)
        self.clicked: set[int] = set()
        self.hidden: set[int] = set()
        self.missing: set[int] = set()
        self.current: int | None = None
        theme.manager().changed.connect(self.update)

    def set_data(self, states: list, clicked, hidden, missing, current: int | None) -> None:
        self.states, self.clicked, self.hidden = states, set(clicked), set(hidden)
        self.missing, self.current = set(missing), current
        self.update()

    def _band(self) -> QRectF:
        return QRectF(1, 5, self.width() - 2, self.H - 10)

    def x_of(self, k: float) -> float:
        b = self._band()
        return b.left() + (k + 0.5) / max(len(self.states), 1) * b.width()

    def k_at(self, x: float) -> int | None:
        n = len(self.states)
        if not n:
            return None
        b = self._band()
        return min(max(int((x - b.left()) / max(b.width(), 1) * n), 0), n - 1)

    def describe(self, k: int) -> str:
        st = self.states[k]
        if k in self.clicked:
            what = "clicked"
        elif k in self.hidden:
            what = "not visible (marked)"
        elif st == "no_data":
            what = "no data (this video's file has ended)"
        elif st == "hidden":
            what = "not visible (between two not-visible marks)"
        elif isinstance(st, tuple):
            what = "interpolated"
        else:
            what = "unlabelled"
        return f"slice {k + 1}: {what}" + (" · needs a label" if k in self.missing else "")

    def mousePressEvent(self, e) -> None:
        k = self.k_at(e.position().x())
        if e.button() == Qt.LeftButton and k is not None:
            self.frameClicked.emit(k)

    def mouseMoveEvent(self, e) -> None:
        k = self.k_at(e.position().x())
        if k is not None:
            QToolTip.showText(e.globalPosition().toPoint(), self.describe(k), self)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        b = self._band()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["track_bg"]))
        p.drawRoundedRect(b, 4, 4)
        n = len(self.states)
        if not n:
            p.end()
            return
        fw = b.width() / n
        acc, hid = QColor(t["accent"]), QColor(t["hidden"])
        pos_fill, hid_fill = QColor(acc), QColor(hid)
        pos_fill.setAlpha(70)
        hid_fill.setAlpha(80)
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(b, 4, 4)
        p.setClipPath(clip)
        for k, st in enumerate(self.states):        # resolved-state band (merged runs keep it cheap)
            if isinstance(st, tuple):
                c = pos_fill
            elif st == "hidden":
                c = hid_fill
            else:
                continue
            p.fillRect(QRectF(b.left() + k * fw, b.top() + b.height() * 0.3, fw + 0.6, b.height() * 0.4), c)
        nd = [k for k, st in enumerate(self.states) if st == "no_data"]
        if nd:                                       # greyed, hatched: cannot be labelled
            r = QRectF(b.left() + nd[0] * fw, b.top(), (nd[-1] + 1 - nd[0]) * fw, b.height())
            p.fillRect(r, QColor(t["border_strong"]))
            p.fillRect(r, QBrush(QColor(t["surface"]), Qt.BDiagPattern))
        p.restore()
        lw = max(1.5, min(3.0, fw * 0.8))
        for k in sorted(self.missing):
            p.setPen(QPen(QColor(t["muted"]), 1.0))
            p.drawLine(QPointF(self.x_of(k), b.bottom() - 1), QPointF(self.x_of(k), b.bottom() - 6))
        p.setPen(QPen(acc, lw))
        for k in self.clicked:
            if k < n:
                p.drawLine(QPointF(self.x_of(k), b.top() + 1), QPointF(self.x_of(k), b.bottom() - 1))
        p.setPen(QPen(hid, lw))
        for k in self.hidden:
            if k < n:
                x = self.x_of(k)
                p.drawLine(QPointF(x, b.center().y()), QPointF(x, b.bottom() - 1))
        p.setPen(QPen(hid, 1.4))
        for k in self.hidden:                        # small x above the tick: "not visible"
            if k < n:
                x, y = self.x_of(k), b.top() + 4
                p.drawLine(QPointF(x - 2.5, y - 2.5), QPointF(x + 2.5, y + 2.5))
                p.drawLine(QPointF(x - 2.5, y + 2.5), QPointF(x + 2.5, y - 2.5))
        if self.current is not None and 0 <= self.current < n:
            x = self.x_of(self.current)
            p.setPen(QPen(QColor(t["text"]), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, self.H))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["text"]))
            p.drawPolygon(QPolygonF([QPointF(x - 4, 0), QPointF(x + 4, 0), QPointF(x, 5)]))
        p.end()


class SkinTrack(QWidget):
    """One video's slice frames 0..L-1 on the Segment page: frames with a skin line as a band, hand-edited
    (pinned) frames as full-height ticks with a diamond cap, frames still without a line as a warning stripe
    along the bottom, frames where tracking was lost (the line repeats the previous frame's) as dots above
    the band, no data (file ended) hatched grey. Click or drag to go to a frame."""
    frameClicked = Signal(int)
    H = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(self.H)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.L = 0
        self.n = 0                       # data_length: k >= n is no data
        self.lined: set[int] = set()
        self.pinned: set[int] = set()
        self.lost: set[int] = set()
        self.current: int | None = None
        theme.manager().changed.connect(self.update)

    def set_data(self, L: int, n: int, lined, pinned, current: int | None, lost=()) -> None:
        self.L, self.n, self.lined, self.pinned, self.current = int(L), int(n), set(lined), set(pinned), current
        self.lost = set(lost)
        self.update()

    def _band(self) -> QRectF:
        return QRectF(1, 5, self.width() - 2, self.H - 10)

    def x_of(self, k: float) -> float:
        b = self._band()
        return b.left() + (k + 0.5) / max(self.L, 1) * b.width()

    def k_at(self, x: float) -> int | None:
        if not self.L:
            return None
        b = self._band()
        return min(max(int((x - b.left()) / max(b.width(), 1) * self.L), 0), self.L - 1)

    def describe(self, k: int) -> str:
        if k >= self.n:
            what = "no data (this video's file has ended)"
        elif k in self.pinned:
            what = "hand-edited (pinned)"
        elif k in self.lost:
            what = "tracking lost (repeats the previous frame's line)"
        elif k in self.lined:
            what = "auto-detected"
        else:
            what = "no skin line yet"
        return f"slice {k + 1}: {what}"

    def mousePressEvent(self, e) -> None:
        k = self.k_at(e.position().x())
        if e.button() == Qt.LeftButton and k is not None:
            self.frameClicked.emit(k)

    def mouseMoveEvent(self, e) -> None:
        k = self.k_at(e.position().x())
        if k is None:
            return
        if e.buttons() & Qt.LeftButton:
            self.frameClicked.emit(k)
        QToolTip.showText(e.globalPosition().toPoint(), self.describe(k), self)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        b = self._band()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["track_bg"]))
        p.drawRoundedRect(b, 4, 4)
        L = self.L
        if not L:
            p.end()
            return
        fw = b.width() / L
        acc = QColor(t["accent"])
        fill = QColor(acc)
        fill.setAlpha(80)
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(b, 4, 4)
        p.setClipPath(clip)

        def runs(test):
            a = None
            for k in range(self.n + 1):
                on = k < self.n and test(k)
                if on and a is None:
                    a = k
                elif not on and a is not None:
                    yield a, k
                    a = None
        for a, z in runs(lambda k: k in self.lined):
            p.fillRect(QRectF(b.left() + a * fw, b.top() + b.height() * 0.3, (z - a) * fw + 0.6, b.height() * 0.4), fill)
        for a, z in runs(lambda k: k not in self.lined):
            p.fillRect(QRectF(b.left() + a * fw, b.bottom() - 3, (z - a) * fw + 0.6, 3), QColor(t["warning"]))
        if self.n < L:                               # greyed, hatched: nothing to segment
            r = QRectF(b.left() + self.n * fw, b.top(), (L - self.n) * fw, b.height())
            p.fillRect(r, QColor(t["border_strong"]))
            p.fillRect(r, QBrush(QColor(t["surface"]), Qt.BDiagPattern))
        p.restore()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["danger"]))
        for k in self.lost:
            if k < L:
                p.drawEllipse(QPointF(self.x_of(k), b.top() + 2.5), 2.0, 2.0)
        lw = max(1.5, min(3.0, fw * 0.8))
        for k in self.pinned:
            if k < L:
                x = self.x_of(k)
                p.setPen(QPen(acc, lw))
                p.drawLine(QPointF(x, b.top() + 3), QPointF(x, b.bottom() - 1))
                p.setPen(Qt.NoPen)
                p.setBrush(acc)
                p.drawPolygon(QPolygonF([QPointF(x, b.top() - 3.5), QPointF(x + 3.5, b.top()),
                                         QPointF(x, b.top() + 3.5), QPointF(x - 3.5, b.top())]))
        if self.current is not None and 0 <= self.current < L:
            x = self.x_of(self.current)
            p.setPen(QPen(QColor(t["text"]), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, self.H))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["text"]))
            p.drawPolygon(QPolygonF([QPointF(x - 4, self.H), QPointF(x + 4, self.H), QPointF(x, self.H - 5)]))
        p.end()
