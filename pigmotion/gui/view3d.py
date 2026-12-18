"""Interactive orthographic 3D view of the fused trajectory (QPainter only) with playback controls.

View: turntable. Rotate world by azimuth `az` about z, then tilt by elevation `el`:
    right  = (cos az, -sin az, 0)                        screen x
    up     = sin el * (sin az, cos az, 0) - cos el * z    screen y (up); +z (deeper) points down for |el| < 90
    toward = cos el * (sin az, cos az, 0) + sin el * z    toward the viewer (painter's depth)
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QSlider, QToolButton, QVBoxLayout, QWidget

from . import theme
from .icons import ThemedIcons
from .plots import _ticks

__all__ = ["Trajectory3D", "Trajectory3DPanel", "basis"]

DEFAULT_AZ, DEFAULT_EL = -35.0, 22.0
EL_LIMIT = 89.0
TRAIL = 18
SPEEDS = (0.25, 0.5, 1.0, 2.0)


def basis(az_deg: float, el_deg: float) -> np.ndarray:
    """(3, 3) rows right, up, toward in world (x, y, z) coordinates (module docstring)."""
    a, e = math.radians(az_deg), math.radians(el_deg)
    h = np.array([math.sin(a), math.cos(a), 0.0])
    zz = np.array([0.0, 0.0, 1.0])
    return np.array([[math.cos(a), -math.sin(a), 0.0], math.sin(e) * h - math.cos(e) * zz,
                     math.cos(e) * h + math.sin(e) * zz])


class Trajectory3D(QWidget):
    """The 3D canvas. Drag rotates, wheel zooms, double-click resets. frameChanged(k) on set_frame."""
    frameChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 200)
        self.xyz = np.zeros((0, 3))
        self.bridged = np.zeros(0, bool)
        self.seen = np.zeros((0, 0), bool)      # (V, L) videos with the feature at k
        self.angles: list[float] = []
        self.flip_y = False
        self.ref_axis = "x"
        self.unit = "px"
        self.frame = 0
        self.show_planes = False
        self.az, self.el, self.zoom = DEFAULT_AZ, DEFAULT_EL, 1.0
        self._drag: QPointF | None = None
        self._cache: tuple | None = None        # (key, projected (L, 3), box corners (8, 3), center, scale)
        theme.manager().changed.connect(self.update)   # colours only: projections stay cached

    def sizeHint(self):
        return QSize(420, 320)

    # -- data / state ------------------------------------------------------------------------
    def set_data(self, xyz, bridged=None, seen=None, angles=(), flip_y=False, unit="px", ref_axis="x") -> None:
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        self.xyz = xyz
        self.bridged = np.zeros(len(xyz), bool) if bridged is None else np.asarray(bridged, bool)
        self.seen = np.zeros((0, len(xyz)), bool) if seen is None else np.asarray(seen, bool)
        self.angles, self.flip_y, self.unit, self.ref_axis = list(angles), flip_y, unit, ref_axis
        self.frame = min(self.frame, max(len(xyz) - 1, 0))
        self._cache = None
        self.update()

    def set_frame(self, k: int) -> None:
        n = len(self.xyz)
        k = 0 if not n else int(k) % n
        if k != self.frame:
            self.frame = k
            self.update()
            self.frameChanged.emit(k)

    def set_view(self, az: float, el: float, zoom: float | None = None) -> None:
        self.az = (az + 180.0) % 360.0 - 180.0
        self.el = min(max(el, -EL_LIMIT), EL_LIMIT)
        if zoom is not None:
            self.zoom = min(max(zoom, 0.2), 20.0)
        self._cache = None
        self.update()

    def reset_view(self) -> None:
        self.set_view(DEFAULT_AZ, DEFAULT_EL, 1.0)

    # -- projection ----------------------------------------------------------------------------
    def _finite(self) -> np.ndarray:
        return self.xyz[np.isfinite(self.xyz).all(axis=1)] if len(self.xyz) else np.zeros((0, 3))

    def _projection(self):
        key = (self.az, self.el, self.zoom, self.width(), self.height(), id(self.xyz))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1:]
        pts = self._finite()
        lo = pts.min(axis=0) if len(pts) else np.full(3, -1.0)
        hi = pts.max(axis=0) if len(pts) else np.full(3, 1.0)
        span = np.maximum(hi - lo, 1e-6)
        pad = np.maximum(span * 0.08, max(span.max() * 0.04, 0.5))
        lo, hi = lo - pad, hi + pad
        center = (lo + hi) / 2
        Bm = basis(self.az, self.el)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        ext = np.abs((corners - center) @ Bm[:2].T).max(axis=0)          # half extents on screen (right, up)
        scale = self.zoom * 0.88 * min((self.width() / 2 - 30) / max(ext[0], 1e-9),
                                       (self.height() / 2 - 18) / max(ext[1], 1e-9))
        proj = (self.xyz - center) @ Bm.T if len(self.xyz) else np.zeros((0, 3))
        self._cache = (key, proj, (lo, hi), center, scale, Bm)
        return self._cache[1:]

    def to_screen(self, world) -> QPointF:
        _, _, center, scale, Bm = self._projection()
        r = (np.asarray(world, float) - center) @ Bm.T
        return QPointF(self.width() / 2 + r[0] * scale, self.height() / 2 + 4 - r[1] * scale)

    # -- interaction ----------------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._drag = e.position()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            d = e.position() - self._drag
            self._drag = e.position()
            self.set_view(self.az - d.x() * 0.5, self.el + d.y() * 0.5)

    def mouseReleaseEvent(self, e) -> None:
        self._drag = None

    def mouseDoubleClickEvent(self, e) -> None:
        self.reset_view()

    def wheelEvent(self, e) -> None:
        d = e.angleDelta().y() or e.pixelDelta().y()
        self.set_view(self.az, self.el, self.zoom * (1.0015 ** d))
        e.accept()

    # -- painting -------------------------------------------------------------------------------
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        p.fillRect(self.rect(), QColor(t["plot_bg"]))
        pts = self._finite()
        if not len(pts):
            p.setPen(QColor(t["muted"]))
            p.setFont(theme.ui_font(12))
            p.drawText(self.rect(), Qt.AlignCenter, "No trajectory yet")
            p.end()
            return
        proj, (lo, hi), center, scale, Bm = self._projection()
        S = lambda w: self.to_screen(w)
        toward = Bm[2]
        back = [lo[d] if toward[d] > 0 else hi[d] for d in range(3)]   # box faces away from the viewer
        grid, faint, muted = QColor(t["grid"]), QColor(t["axis"]), QColor(t["muted"])
        # back planes: outline + grid on the z one, shadows of the path on all three
        for d in range(3):
            a, b = [j for j in range(3) if j != d]
            for v in _ticks(lo[a], hi[a], 5, 2):
                p.setPen(QPen(grid, 1))
                w0, w1 = np.empty(3), np.empty(3)
                w0[d] = w1[d] = back[d]
                w0[a] = w1[a] = v
                w0[b], w1[b] = lo[b], hi[b]
                p.drawLine(S(w0), S(w1))
            sh = self.xyz.copy()
            sh[:, d] = back[d]
            col = QColor(t["axis"])
            col.setAlpha(90)
            p.setPen(QPen(col, 1.2))
            self._polyline(p, sh, None)
        # axes along the box edges from the back corner, with tick values
        corner = np.array(back, float)
        p.setFont(theme.ui_font(10))
        for d, name in enumerate("xyz"):
            end = corner.copy()
            end[d] = hi[d] if corner[d] == lo[d] else lo[d]
            p.setPen(QPen(faint, 1.3))
            p.drawLine(S(corner), S(end))
            p.setPen(muted)
            for v in _ticks(lo[d], hi[d], 4, 2):
                w = corner.copy()
                w[d] = v
                q = S(w)
                p.drawText(QRectF(q.x() - 24, q.y() + 2, 48, 14), Qt.AlignCenter, f"{v:.3g}")
            q = S(end)
            p.setPen(QColor(t[name]))
            p.setFont(theme.ui_font(11, bold=True))
            p.drawText(QPointF(q.x() + 4, q.y() - 4), name + (" ↓" if name == "z" else ""))
            p.setFont(theme.ui_font(10))
        if self.show_planes and self.angles:
            self._planes(p, lo, hi, S)
        # path: solid where seen, dashed where bridged
        p.setPen(QPen(theme.color("accent"), 2.0))
        self._polyline(p, self.xyz, self.bridged)
        # origin, current frame and trail
        p.setPen(QPen(QColor(t["text"]), 1.5))
        p.setBrush(QColor(t["plot_bg"]))
        if np.isfinite(self.xyz[0]).all():
            p.drawEllipse(S(self.xyz[0]), 4, 4)
        n = len(self.xyz)
        acc = theme.color("accent")
        for j, k in self.trail_frames():
            if not np.isfinite(self.xyz[k]).all():
                continue
            c = QColor(acc)
            c.setAlpha(int(200 * (1 - j / TRAIL)))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawEllipse(S(self.xyz[k]), 2.5, 2.5)
        if 0 <= self.frame < n and np.isfinite(self.xyz[self.frame]).all():
            p.setPen(QPen(QColor(t["text"]), 1.5))
            p.setBrush(acc)
            p.drawEllipse(S(self.xyz[self.frame]), 6, 6)
        self._triad(p, Bm, t)
        p.setPen(muted)
        p.setFont(theme.ui_font(11))
        p.drawText(QRectF(8, 4, self.width() - 16, 18), Qt.AlignRight | Qt.AlignVCenter,
                   f"{self.unit} · frame {self.frame}" + (" (bridged)" if n and self.bridged[self.frame] else ""))
        p.setFont(theme.ui_font(10))
        p.drawText(QRectF(8, self.height() - 18, self.width() - 16, 16), Qt.AlignRight | Qt.AlignVCenter,
                   "drag: rotate · scroll: zoom · double-click: reset")
        p.end()

    def trail_frames(self) -> list[tuple[int, int]]:
        """(age j, frame k) of the fading trail, oldest first. Closed loop: frame L-1 is frame 0, so the
        trail continues backwards from frame 0 into L-2, L-3, ... (never repeating frame 0 as L-1)."""
        n = len(self.xyz)
        out = []
        for j in range(TRAIL, 0, -1):
            k = self.frame - j
            if k < 0 and n > 2:
                k += n - 1
            if 0 <= k < n:
                out.append((j, k))
        return out

    def _polyline(self, p: QPainter, xyz: np.ndarray, dashed) -> None:
        from .plots import _draw_segments, _segments
        if not len(xyz):
            return
        pts = [self.to_screen(w) if np.isfinite(w).all() else QPointF(math.nan, math.nan) for w in xyz]
        xs = np.array([q.x() for q in pts])
        ys = np.array([q.y() for q in pts])
        _draw_segments(p, _segments(xs, ys, dashed), p.pen())

    def _planes(self, p: QPainter, lo, hi, S) -> None:
        R = float(np.abs(np.concatenate([lo[:2], hi[:2]])).max())
        for i, a in enumerate(self.angles):
            r = math.radians(a)
            ax = np.array([math.cos(r), (-1 if self.flip_y else 1) * math.sin(r), 0.0])
            if self.ref_axis == "y":
                ax[:2] = ax[1::-1].copy()
            quad = [S(R * ax + [0, 0, lo[2]]), S(-R * ax + [0, 0, lo[2]]), S(-R * ax + [0, 0, hi[2]]),
                    S(R * ax + [0, 0, hi[2]])]
            on = self.seen.shape[0] > i and 0 <= self.frame < self.seen.shape[1] and self.seen[i, self.frame]
            c = theme.color("accent" if on else "axis")
            edge = QColor(c)
            edge.setAlpha(150 if on else 60)
            c.setAlpha(45 if on else 10)
            p.setPen(QPen(edge, 1))
            p.setBrush(c)
            p.drawPolygon(QPolygonF(quad))
        p.setBrush(Qt.NoBrush)

    def _triad(self, p: QPainter, Bm: np.ndarray, t: dict) -> None:
        o = QPointF(34, self.height() - 30)
        for d, name in enumerate("xyz"):
            v = Bm[:2, d]                      # right, up components of world axis d
            end = QPointF(o.x() + 20 * v[0], o.y() - 20 * v[1])
            p.setPen(QPen(QColor(t[name]), 2))
            p.drawLine(o, end)
            p.setFont(theme.ui_font(10, bold=True))
            p.drawText(QPointF(end.x() + 2 * np.sign(v[0]) - 3, end.y() - 2 * np.sign(v[1]) + 4), name)


class Trajectory3DPanel(QWidget):
    """Canvas + play/pause, frame slider, speed and probe-plane toggle. Playback stops when hidden."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._icons = ThemedIcons()
        self.fps = 30.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.view = Trajectory3D()
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.play_btn = QToolButton()
        self.play_btn.setToolTip("Play / pause (loops)")
        self.play_btn.setFixedSize(30, 28)
        self._icons.bind(self.play_btn, "play")
        self.play_btn.clicked.connect(self.toggle_play)
        row.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.view.set_frame)
        self.view.frameChanged.connect(self._sync_slider)
        row.addWidget(self.slider, 1)
        self.speed = QComboBox()
        for sp in SPEEDS:
            self.speed.addItem(f"{sp:g}×", sp)
        self.speed.setCurrentIndex(SPEEDS.index(1.0))
        self.speed.setToolTip("Playback speed relative to real time")
        self.speed.currentIndexChanged.connect(lambda _: self._restart())
        row.addWidget(self.speed)
        self.planes = QCheckBox("Probe planes")
        self.planes.setToolTip("Show each video's image plane; planes that see the feature at this frame are highlighted")
        self.planes.toggled.connect(self._planes)
        row.addWidget(self.planes)
        lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def set_data(self, xyz, bridged=None, seen=None, angles=(), flip_y=False, unit="px", fps=30.0,
                 ref_axis="x") -> None:
        self.fps = fps or 30.0
        self.view.set_data(xyz, bridged, seen, angles, flip_y, unit, ref_axis)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(self.view.xyz) - 1, 0))
        self.slider.setValue(self.view.frame)
        self.slider.blockSignals(False)
        self._restart()

    @property
    def playing(self) -> bool:
        return self.timer.isActive()

    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
        elif len(self.view.xyz) > 1:
            self.timer.start(self._interval())
            self._icons.set(self.play_btn, "pause")

    def stop(self) -> None:
        self.timer.stop()
        self._icons.set(self.play_btn, "play")

    def _interval(self) -> int:
        return max(10, int(1000 / (self.fps * self.speed.currentData())))

    def _restart(self) -> None:
        if self.playing:
            self.timer.start(self._interval())

    def _tick(self) -> None:
        n = len(self.view.xyz)                         # closed loop: frame L-1 is frame 0, so wrap to 1
        self.view.set_frame(self.view.frame + 1 if self.view.frame + 1 < n else min(1, n - 1))

    def _sync_slider(self, k: int) -> None:
        if self.slider.value() != k:
            self.slider.blockSignals(True)
            self.slider.setValue(k)
            self.slider.blockSignals(False)

    def _planes(self, on: bool) -> None:
        self.view.show_planes = on
        self.view.update()

    def hideEvent(self, e) -> None:
        self.stop()
        super().hideEvent(e)
