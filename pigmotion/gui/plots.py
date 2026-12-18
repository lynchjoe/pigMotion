"""Lightweight QPainter plots: x/y/z traces, 2D path projections, and the probe-axis compass."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .timeline import nice_step

__all__ = ["TracePlot", "PathPlot", "Compass"]


def _ticks(lo: float, hi: float, n: int, min_count: int = 3) -> list[float]:
    s = nice_step(hi - lo, n)
    while True:
        t0 = math.ceil(lo / s) * s
        out = [t0 + i * s for i in range(int((hi - t0) / s + 1e-9) + 1)]
        if len(out) >= min_count or s < (hi - lo) * 1e-3:
            return out
        m = round(s / 10 ** math.floor(math.log10(s)))   # 1, 2 or 5 -> next smaller nice step
        s = s / 2 if m in (1, 2) else s * 2 / 5


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 10 or v == 0 else f"{v:.3g}"


def _range(arrs: list[np.ndarray], pad: float = 0.08, min_span: float = 1.0) -> tuple[float, float] | None:
    vals = np.concatenate([a[np.isfinite(a)] for a in arrs]) if arrs else np.array([])
    if vals.size == 0:
        return None
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < min_span:
        c = (hi + lo) / 2
        lo, hi = c - min_span / 2, c + min_span / 2
    d = (hi - lo) * pad
    return lo - d, hi + d


def _polyline_with_gaps(xs: np.ndarray, ys: np.ndarray) -> list[QPolygonF]:
    out, cur = [], []
    for x, y in zip(xs, ys):
        if np.isfinite(x) and np.isfinite(y):
            cur.append(QPointF(float(x), float(y)))
        elif cur:
            out.append(QPolygonF(cur))
            cur = []
    if cur:
        out.append(QPolygonF(cur))
    return out


def _segments(xs: np.ndarray, ys: np.ndarray, dashed: np.ndarray | None) -> list[tuple[QPolygonF, bool]]:
    """Polylines split at NaN gaps and where the dashed mask (bridged frames) starts or stops; a step
    touching a dashed frame is dashed."""
    out, cur, cur_d = [], [], False
    n = len(xs)
    for j in range(n):
        ok = np.isfinite(xs[j]) and np.isfinite(ys[j])
        if not ok:
            if cur:
                out.append((QPolygonF(cur), cur_d))
            cur = []
            continue
        pt = QPointF(float(xs[j]), float(ys[j]))
        if cur:
            d = dashed is not None and bool(dashed[j] or dashed[j - 1])
            if len(cur) > 1 and d != cur_d:
                out.append((QPolygonF(cur), cur_d))
                cur = [cur[-1]]
            cur_d = d
        cur.append(pt)
    if cur:
        out.append((QPolygonF(cur), cur_d))
    return out


def _draw_segments(p: QPainter, segs, pen: QPen) -> None:
    for poly, d in segs:
        q = QPen(pen)
        if d:
            q.setStyle(Qt.DashLine)
        p.setPen(q)
        if poly.size() == 1:
            p.setBrush(pen.color())
            p.drawEllipse(poly[0], 2, 2)
        else:
            p.drawPolyline(poly)


class _Plot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(160, 120)
        self.title = ""
        self.message = ""
        theme.manager().changed.connect(self.update)

    def _frame(self, p: QPainter, plot: QRectF) -> None:
        t = theme.tokens()
        p.fillRect(self.rect(), QColor(t["plot_bg"]))
        if self.title:
            p.setPen(QColor(t["text"]))
            p.setFont(theme.ui_font(12, bold=True))
            p.drawText(QRectF(8, 2, self.width() - 16, 20), Qt.AlignLeft | Qt.AlignVCenter, self.title)

    def _message(self, p: QPainter, plot: QRectF) -> None:
        if not self.message:
            return
        t = theme.tokens()
        f = theme.ui_font(12)
        p.setFont(f)
        fm = QFontMetricsF(f)
        r = fm.boundingRect(QRectF(0, 0, plot.width() - 24, 200), Qt.TextWordWrap | Qt.AlignCenter, self.message)
        box = QRectF(plot.center().x() - r.width() / 2 - 10, plot.center().y() - r.height() / 2 - 6,
                     r.width() + 20, r.height() + 12)
        bg = QColor(t["surface_alt"])
        bg.setAlpha(235)
        p.setPen(QPen(QColor(t["border"]), 1))
        p.setBrush(bg)
        p.drawRoundedRect(box, 6, 6)
        p.setPen(QColor(t["muted"]))
        p.drawText(box, Qt.TextWordWrap | Qt.AlignCenter, self.message)


class TracePlot(_Plot):
    """x, y, z vs frame. Series values may contain NaN (drawn as gaps)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.k = np.zeros(0)
        self.series: list[tuple[str, np.ndarray, str]] = []
        self.unit = "px"
        self.cursor: int | None = None
        self.dashed: np.ndarray | None = None   # (L,) bool: bridged frames drawn dashed
        self.xlabel = "synced frame"

    def sizeHint(self):
        return QSize(380, 200)

    def set_data(self, k: np.ndarray, series: list[tuple[str, np.ndarray, str]], unit: str = "px",
                 cursor: int | None = None, message: str = "", dashed: np.ndarray | None = None) -> None:
        self.k, self.series, self.unit, self.cursor, self.message = k, series, unit, cursor, message
        self.dashed = dashed
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        top = 24 if self.title else 8
        band = 18 if self.message else 0      # message sits in its own band above the axes (D8)
        plot = QRectF(46, top + 18 + band, self.width() - 56,
                      self.height() - top - 18 - band - (34 if self.xlabel else 22))
        self._frame(p, plot)
        f = theme.ui_font(11)
        p.setFont(f)
        n = len(self.k)
        yr = _range([s[1] for s in self.series]) or (-1.0, 1.0)
        xr = (0.0, float(max(n - 1, 1)))
        X = lambda v: plot.left() + (v - xr[0]) / (xr[1] - xr[0]) * plot.width()
        Y = lambda v: plot.bottom() - (v - yr[0]) / (yr[1] - yr[0]) * plot.height()
        # grid + ticks
        for v in _ticks(*yr, max(3, int(plot.height() / 28))):
            y = Y(v)
            p.setPen(QPen(QColor(t["grid"]), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(0, y - 8, plot.left() - 5, 16), Qt.AlignRight | Qt.AlignVCenter, _fmt(v))
        for v in _ticks(*xr, max(2, int(plot.width() / 70))):
            x = X(v)
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(x - 30, plot.bottom() + 3, 60, 14), Qt.AlignCenter, f"{v:g}")
        if yr[0] < 0 < yr[1]:
            p.setPen(QPen(QColor(t["axis"]), 1))
            p.drawLine(QPointF(plot.left(), Y(0)), QPointF(plot.right(), Y(0)))
        p.setPen(QColor(t["muted"]))
        p.drawText(QRectF(plot.left(), plot.bottom() + 17, plot.width(), 14), Qt.AlignHCenter, self.xlabel)
        if self.cursor is not None and n:
            p.setPen(QPen(QColor(t["axis"]), 1, Qt.DashLine))
            p.drawLine(QPointF(X(self.cursor), plot.top()), QPointF(X(self.cursor), plot.bottom()))
        # series
        p.save()
        p.setClipRect(plot.adjusted(-2, -2, 2, 2))
        for name, vals, ck in self.series:
            pen = QPen(QColor(t[ck]), 2.0)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            xs = np.array([X(v) for v in self.k]) if n else np.zeros(0)
            ys = np.array([Y(v) if np.isfinite(v) else np.nan for v in vals])
            _draw_segments(p, _segments(xs, ys, self.dashed), pen)
        p.restore()
        # legend: name + last finite value
        x = plot.left()
        p.setFont(theme.ui_font(11, bold=True))
        fm = QFontMetricsF(p.font())
        c = self.cursor if self.cursor is not None and 0 <= self.cursor < n else None
        for name, vals, ck in self.series:
            fin = vals[np.isfinite(vals)]
            if not fin.size:
                txt = f"{name}  n/a"
            elif c is not None and np.isfinite(vals[c]):
                txt = f"{name}  {vals[c]:+.1f}"
            else:
                txt = name
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t[ck]) if fin.size else QColor(t["faint"]))
            p.drawRoundedRect(QRectF(x, top + 3, 10, 10), 2, 2)
            p.setPen(QColor(t["text"] if fin.size else t["faint"]))
            p.drawText(QPointF(x + 14, top + 12), txt)
            x += 14 + fm.horizontalAdvance(txt) + 14
        p.setPen(QColor(t["muted"]))
        p.setFont(theme.ui_font(11))
        p.drawText(QRectF(plot.left(), top, plot.width(), 16), Qt.AlignRight | Qt.AlignVCenter, self.unit)
        if self.message:
            p.setFont(theme.ui_font(11))
            p.setPen(QColor(t["warning"]))
            p.drawText(QRectF(plot.left(), top + 18, plot.width(), band), Qt.AlignLeft | Qt.AlignVCenter,
                       QFontMetricsF(p.font()).elidedText(self.message, Qt.ElideRight, plot.width()))
        p.end()


class PathPlot(_Plot):
    """Equal-aspect 2D projection of the trajectory, e.g. (x, y) or (x, z) with +z drawn downward."""

    def __init__(self, a: str, b: str, parent=None, b_down: bool = False):
        super().__init__(parent)
        self.a, self.b, self.b_down = a, b, b_down
        self.title = f"{a}–{b}" + ("  (+z deeper ↓)" if b_down else "")
        self.pa = np.zeros(0)
        self.pb = np.zeros(0)
        self.unit = "px"
        self.current: int | None = None
        self.dashed: np.ndarray | None = None

    def sizeHint(self):
        return QSize(190, 190)

    def set_data(self, pa: np.ndarray, pb: np.ndarray, unit: str = "px", current: int | None = None,
                 message: str = "", dashed: np.ndarray | None = None) -> None:
        self.pa, self.pb, self.unit, self.current, self.message = pa, pb, unit, current, message
        self.dashed = dashed
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        plot = QRectF(40, 26, self.width() - 50, self.height() - 26 - 18)
        self._frame(p, plot)
        p.setPen(QColor(t["muted"]))
        p.setFont(theme.ui_font(11))
        p.drawText(QRectF(8, 2, self.width() - 16, 20), Qt.AlignRight | Qt.AlignVCenter, self.unit)
        ok = np.isfinite(self.pa) & np.isfinite(self.pb)
        ra = _range([self.pa[ok]], pad=0.12) or (-1.0, 1.0)
        rb = _range([self.pb[ok]], pad=0.12) or (-1.0, 1.0)
        # equal aspect: expand the smaller span
        sa, sb = ra[1] - ra[0], rb[1] - rb[0]
        s = max(sa / plot.width(), sb / plot.height())
        ca, cb = sum(ra) / 2, sum(rb) / 2
        ra = (ca - s * plot.width() / 2, ca + s * plot.width() / 2)
        rb = (cb - s * plot.height() / 2, cb + s * plot.height() / 2)
        X = lambda v: plot.left() + (v - ra[0]) / (ra[1] - ra[0]) * plot.width()
        Y = (lambda v: plot.top() + (v - rb[0]) / (rb[1] - rb[0]) * plot.height()) if self.b_down else \
            (lambda v: plot.bottom() - (v - rb[0]) / (rb[1] - rb[0]) * plot.height())
        p.setPen(QPen(QColor(t["grid"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(plot)
        p.setPen(QColor(t["muted"]))
        for v in _ticks(*ra, max(3, int(plot.width() / 50))):
            p.drawText(QRectF(X(v) - 25, plot.bottom() + 2, 50, 14), Qt.AlignCenter, _fmt(v))
        for v in _ticks(*rb, max(3, int(plot.height() / 30))):
            p.drawText(QRectF(0, Y(v) - 7, plot.left() - 4, 14), Qt.AlignRight | Qt.AlignVCenter, _fmt(v))
        if ok.any():
            xs = np.array([X(v) if np.isfinite(v) else np.nan for v in self.pa])
            ys = np.array([Y(v) if np.isfinite(v) else np.nan for v in self.pb])
            p.save()
            p.setClipRect(plot)
            p.setBrush(Qt.NoBrush)
            _draw_segments(p, _segments(xs, ys, self.dashed), QPen(theme.color("accent"), 1.8))
            first = int(np.flatnonzero(ok)[0])
            p.setPen(QPen(QColor(t["text"]), 1.5))
            p.setBrush(QColor(t["plot_bg"]))
            p.drawEllipse(QPointF(xs[first], ys[first]), 4, 4)
            cur = self.current if self.current is not None and self.current < len(ok) and ok[self.current] \
                else int(np.flatnonzero(ok)[-1])
            p.setBrush(theme.color("accent"))
            p.drawEllipse(QPointF(xs[cur], ys[cur]), 4.5, 4.5)
            p.restore()
        self._message(p, plot)
        p.end()


class Compass(QWidget):
    """World x-y plane (+x right, +y up): each video's image plane as a line through the origin, with a dot
    at its image-right end."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.angles: list[float] = []
        self.flip_y = False
        self.ref_axis = "x"
        self.x_sign = 1
        self.ref: int | None = None
        self.second: int | None = None      # the video the second orientation question is about
        self.setMinimumSize(200, 200)
        theme.manager().changed.connect(self.update)

    def sizeHint(self):
        return QSize(260, 260)

    def set_data(self, angles: list[float], flip_y: bool, ref: int | None, ref_axis: str = "x", x_sign: int = 1,
                 second: int | None = None) -> None:
        self.angles, self.flip_y, self.ref = angles, flip_y, ref
        self.ref_axis, self.x_sign, self.second = ref_axis, x_sign, second
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        c = QPointF(self.width() / 2, self.height() / 2)
        R = min(self.width(), self.height()) / 2 - 36
        # label at most every ~14 deg so many videos don't pile up (reference always labelled)
        order = sorted(range(len(self.angles)), key=lambda j: (j != self.ref, j != self.second, self.angles[j] % 360))
        shown: list[float] = []
        labelled = set()
        for j in order:
            a = self.angles[j] % 360
            if all(min(abs(a - b), 360 - abs(a - b)) >= 14 for b in shown):
                shown.append(a)
                labelled.add(j)
        p.setPen(QPen(QColor(t["grid"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, R, R)
        p.setFont(theme.ui_font(10))
        for j, a in enumerate(self.angles):
            r = math.radians(a)
            dx, dy = self.x_sign * math.cos(r), self.x_sign * (-1 if self.flip_y else 1) * math.sin(r)
            if self.ref_axis == "y":
                dx, dy = dy, dx
            tip = QPointF(c.x() + dx * R, c.y() - dy * R)        # screen y up = +y; tip = image-right end
            tail = QPointF(c.x() - dx * R, c.y() + dy * R)
            is_ref = j in (self.ref, self.second)
            p.setPen(QPen(theme.color("accent") if is_ref else QColor(t["axis"]), 2.4 if is_ref else 1.3))
            p.drawLine(tail, tip)
            p.setBrush(theme.color("accent") if is_ref else QColor(t["axis"]))
            p.drawEllipse(tip, 3, 3)
            if j in labelled:
                p.setPen(QColor(t["text"] if is_ref else t["muted"]))
                lp = QPointF(c.x() + dx * (R + 16), c.y() - dy * (R + 16))
                p.drawText(QRectF(lp.x() - 20, lp.y() - 8, 40, 16), Qt.AlignCenter, f"{a:g}°")
        # axes arrows
        for (dx, dy, lbl) in ((1, 0, "+x"), (0, 1, "+y")):
            end = QPointF(c.x() + dx * R * 0.45, c.y() - dy * R * 0.45)
            p.setPen(QPen(QColor(t["text"]), 2))
            p.drawLine(c, end)
            ang = math.atan2(-(end.y() - c.y()), end.x() - c.x())
            hd = [QPointF(end.x() - 8 * math.cos(ang - 0.45), end.y() + 8 * math.sin(ang - 0.45)),
                  end, QPointF(end.x() - 8 * math.cos(ang + 0.45), end.y() + 8 * math.sin(ang + 0.45))]
            p.drawPolyline(QPolygonF(hd))
            p.setFont(theme.ui_font(12, bold=True))
            p.drawText(QPointF(end.x() + (6 if dx else -8), end.y() + (5 if dx else -6)), lbl)
        p.end()
