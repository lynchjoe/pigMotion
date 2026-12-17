"""Views of the skin surface and the two-speed volume on the Volume page (QPainter only): height map (seen
from the array), cross-section through an azimuth, and a rotatable 3D mesh. All draw one Scene (one time step).

World frame as in surface.py (CONVENTIONS): +z deeper; seen from the transducer looking along +z, +y is
90 deg counter-clockwise from +x, so (x, y, z) is left-handed. The height map is that view (+x right, +y up);
the 3D view is the same rigid scene from any direction (surface_basis), so its top view from the array side
is the height map. The array is on the sphere of radius depth_mm about the origin, at z < 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .imageview import outlined_text
from .plots import _fmt, _ticks
from .view3d import EL_LIMIT

__all__ = ["Scene", "HeightMapView", "SectionView", "Surface3D", "ramp_lut", "sample_bilinear", "surface_basis",
           "MESH_CELLS"]

MESH_CELLS = 26                      # 3D mesh is decimated to at most this many cells per side
RAMP = ((0.0, (0xE6, 0xF1, 0xFA)), (0.5, (0x5A, 0xA1, 0xDA)), (1.0, (0x0B, 0x3C, 0x6E)))   # one hue, light -> dark
DEFAULT_AZ3, DEFAULT_EL3 = 30.0, 24.0     # el > 0: seen from the array side (surface_basis)


def surface_basis(az_deg: float, el_deg: float) -> np.ndarray:
    """(3, 3) rows right, up, toward-the-viewer in world (x, y, z) for the surface's 3D view.

    The world frame is left-handed, so this is a turntable camera in the right-handed (x, y, -z): azimuth
    about the depth axis, elevation above the x-y plane on the array side.
        right  = (cos az, sin az, 0)
        up     = (-sin az sin el, cos az sin el, -cos el)     +z (deeper) points down for |el| < 90
        toward = ( sin az cos el, -cos az cos el, -sin el)    el > 0: the viewer is on the array side
    az = 0, el = 90 is the height map: +x right, +y up. (view3d.basis, used for the motion trajectory, is
    a different camera and would show this scene mirrored.)"""
    a, e = math.radians(az_deg), math.radians(el_deg)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    return np.array([[ca, sa, 0.0], [-sa * se, ca * se, -ce], [sa * ce, -ca * ce, -se]])


def ramp_lut(n: int = 256) -> np.ndarray:
    """(n, 3) uint8 sequential ramp: shallow skin (toward the array) light, deeper dark."""
    t = np.linspace(0.0, 1.0, n)
    xs = [s for s, _ in RAMP]
    return np.stack([np.interp(t, xs, [c[j] for _, c in RAMP]) for j in range(3)], axis=1).round().astype(np.uint8)


_LUT = ramp_lut()


def ramp_color(t: float) -> QColor:
    r, g, b = _LUT[int(round(min(max(t, 0.0), 1.0) * 255))]
    return QColor(int(r), int(g), int(b))


def sample_bilinear(grid: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, xs, ys) -> np.ndarray:
    """grid (nx, ny) on the regular axes x_mm, y_mm, evaluated at points (xs, ys); clamped at the edges."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    g = np.asarray(grid, float)

    def frac(v, ax):
        if len(ax) < 2:
            return np.zeros(v.shape, int), np.zeros(v.shape)
        f = np.clip((v - ax[0]) / (ax[1] - ax[0]), 0.0, len(ax) - 1.0)
        i = np.minimum(f.astype(int), len(ax) - 2)
        return i, f - i
    i, tx = frac(xs, x_mm)
    j, ty = frac(ys, y_mm)
    i1, j1 = np.minimum(i + 1, g.shape[0] - 1), np.minimum(j + 1, g.shape[1] - 1)
    return ((1 - tx) * (1 - ty) * g[i, j] + tx * (1 - ty) * g[i1, j] + (1 - tx) * ty * g[i, j1]
            + tx * ty * g[i1, j1])


@dataclass
class Scene:
    """One time step of a SurfaceResult plus what the views draw around it."""
    x_mm: np.ndarray
    y_mm: np.ndarray
    height: np.ndarray                  # (nx, ny) skin z in mm
    measured: np.ndarray                # (nx, ny) bool
    z_range: tuple[float, float]        # colour scale over all steps
    depth_mm: float
    below_mm: float
    c_above: float
    c_below: float
    frame: int = 0
    aperture_mm: float | None = None
    crossing_rho: np.ndarray | None = None    # (P,) where the rim ray enters the skin, per azimuth
    measured_rho: np.ndarray | None = None    # (P,)
    phi_deg: np.ndarray | None = None         # (P,)
    spokes: list[tuple[float, str]] = field(default_factory=list)   # (azimuth of image-right in deg, label)

    @property
    def half(self) -> float:
        return float(self.x_mm[-1]) if len(self.x_mm) else 0.0

    @property
    def alpha(self) -> float | None:
        """Rim half-angle in rad."""
        if not self.aperture_mm or not 0 < self.aperture_mm < 2 * self.depth_mm:
            return None
        return math.asin(self.aperture_mm / (2 * self.depth_mm))

    def z_at(self, xs, ys) -> np.ndarray:
        return sample_bilinear(self.height, self.x_mm, self.y_mm, xs, ys)

    def measured_at(self, xs, ys) -> np.ndarray:
        d = (self.x_mm[1] - self.x_mm[0]) if len(self.x_mm) > 1 else 1.0
        i = np.clip(np.rint((np.asarray(xs, float) - self.x_mm[0]) / d).astype(int), 0, len(self.x_mm) - 1)
        j = np.clip(np.rint((np.asarray(ys, float) - self.y_mm[0]) / d).astype(int), 0, len(self.y_mm) - 1)
        return self.measured[i, j]

    def ring_xyz(self) -> np.ndarray | None:
        """(P + 1, 3) closed curve where the beam cone's rim meets the skin."""
        if self.crossing_rho is None:
            return None
        phi = np.radians(np.append(self.phi_deg, self.phi_deg[0]))
        rho = np.append(self.crossing_rho, self.crossing_rho[0])
        x, y = rho * np.cos(phi), rho * np.sin(phi)
        return np.column_stack([x, y, self.z_at(x, y)])

    def ring_outside(self) -> np.ndarray | None:
        """(P + 1,) bool: the crossing lies beyond the measured skin at that azimuth."""
        if self.crossing_rho is None:
            return None
        bad = self.crossing_rho > self.measured_rho + 1e-9
        return np.append(bad, bad[0])


class _View(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(240, 200)
        self.scene: Scene | None = None
        self.message = "No surface yet"
        theme.manager().changed.connect(self.update)

    def sizeHint(self):
        return QSize(460, 360)

    def set_scene(self, scene: Scene | None, message: str = "") -> None:
        self.scene = scene
        self.message = message or ("" if scene is not None else "No surface yet")
        self._scene_changed()
        self.update()

    def _scene_changed(self) -> None:
        pass

    def _empty(self, p: QPainter) -> bool:
        t = theme.tokens()
        p.fillRect(self.rect(), QColor(t["plot_bg"]))
        if self.scene is not None:
            return False
        p.setPen(QColor(t["muted"]))
        p.setFont(theme.ui_font(12))
        p.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        return True


class HeightMapView(_View):
    """Top-down: colour = skin z; area beyond the measured skin (edge-held) dimmed and hatched, the measured
    footprint outlined; video directions; the ring where the beam cone's rim meets the skin; the section line."""

    NOTE = "seen from the array, looking along +z · each N° label is at that video's image-right end"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.section_deg: float | None = None
        self._img: QImage | None = None
        self._edges: list[tuple[QPointF, QPointF]] = []

    def _scene_changed(self) -> None:
        sc = self.scene
        self._img, self._edges = None, []
        if sc is None:
            return
        lo, hi = sc.z_range
        idx = np.clip((sc.height - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255).astype(np.uint8)
        rgb = _LUT[idx].astype(np.float32)                       # (nx, ny, 3)
        bg = QColor(theme.tokens()["plot_bg"])
        dim = ~sc.measured
        rgb[dim] = 0.45 * rgb[dim] + 0.55 * np.array([bg.red(), bg.green(), bg.blue()], np.float32)
        arr = np.ascontiguousarray(rgb.round().astype(np.uint8).transpose(1, 0, 2)[::-1])   # rows: y descending
        h, w = arr.shape[:2]
        self._img = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        # footprint outline: grid edges between measured and edge-held cells, in cell units
        m = sc.measured
        ex, ey = np.nonzero(m[1:, :] != m[:-1, :])               # between ix and ix + 1
        self._edges = [((i + 1.0, j), (i + 1.0, j + 1.0)) for i, j in zip(ex.tolist(), ey.tolist())]
        ex, ey = np.nonzero(m[:, 1:] != m[:, :-1])
        self._edges += [((i, j + 1.0), (i + 1.0, j + 1.0)) for i, j in zip(ex.tolist(), ey.tolist())]

    def layout(self) -> tuple[QRectF, float, float]:
        """(plot rect, half-extent of the box in mm incl. the outer half voxel, px per mm)."""
        sc = self.scene
        nx = len(sc.x_mm)
        d = (sc.x_mm[1] - sc.x_mm[0]) if nx > 1 else 1.0
        ext = sc.half + d / 2                                    # outer edge of the outer cells
        bar_w = 84                                               # colour bar and its tick values
        side = max(40.0, min(self.width() - 52 - bar_w - 8, self.height() - 34 - 42))
        plot = QRectF(52 + (self.width() - 52 - bar_w - 8 - side) / 2, 34, side, side)
        return plot, ext, side / (2 * ext)

    def to_screen(self, x: float, y: float) -> QPointF:
        """Widget position of world (x, y) mm: +x right, +y up (the view from the array along +z)."""
        plot, _, s = self.layout()
        return QPointF(plot.center().x() + x * s, plot.center().y() - y * s)

    def ring_leaves_box(self) -> bool:
        """The beam cone meets the skin beyond the box somewhere (that part of the ring is not drawn)."""
        ring = self.scene.ring_xyz() if self.scene is not None else None
        if ring is None:
            return False
        _, ext, _ = self.layout()
        return bool((np.abs(ring[:, :2]) > ext + 1e-9).any())

    def caption(self) -> str:
        """The line above the map (also used by tests)."""
        sc = self.scene
        parts = []
        bad = sc.ring_outside()
        if bad is not None:                           # first: it is what gets cut last in a narrow window
            parts.append(("ring: beam cone meets the skin, partly OUTSIDE this box" if self.ring_leaves_box() else
                          "ring: beam cone meets the skin") + (" (red: outside the measured skin)" if bad.any() else ""))
        parts.append("hatched: edge held beyond the measured skin" if not sc.measured.all() else "all measured")
        return " · ".join(parts)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        if self._empty(p):
            p.end()
            return
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        sc = self.scene
        nx, ny = len(sc.x_mm), len(sc.y_mm)
        plot, ext, s = self.layout()
        side = plot.width()
        X = lambda x: plot.center().x() + x * s
        Y = lambda y: plot.center().y() - y * s
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(plot, self._img)
        p.save()
        p.setClipRect(plot)
        # edge-held area: hatch
        hatch = QColor(t["text"])
        hatch.setAlpha(40)
        held = QPainterPath()
        held.addRect(plot)
        cell = side / nx
        cx = lambda i: plot.left() + i * cell
        cy = lambda j: plot.bottom() - j * cell
        if not sc.measured.all():
            ms = QPainterPath()
            for i in range(nx):                                  # runs of measured cells per column
                col = sc.measured[i]
                js = np.flatnonzero(np.diff(np.concatenate([[False], col, [False]]).astype(np.int8)))
                for a, b in zip(js[::2], js[1::2]):
                    ms.addRect(QRectF(cx(i), cy(b), cell, (b - a) * cell))
            p.fillPath(held.subtracted(ms), QBrush(hatch, Qt.BDiagPattern))
        # measured footprint outline
        p.setPen(QPen(QColor(t["text"]), 1.4))
        for (a0, b0), (a1, b1) in self._edges:
            p.drawLine(QPointF(cx(a0), cy(b0)), QPointF(cx(a1), cy(b1)))
        # video planes through the axis
        faint = QColor(t["text"])
        faint.setAlpha(70)
        p.setPen(QPen(faint, 1.0))
        R = ext * 1.5
        for az, _ in sc.spokes:
            a = math.radians(az)
            p.drawLine(QPointF(X(-R * math.cos(a)), Y(-R * math.sin(a))), QPointF(X(R * math.cos(a)), Y(R * math.sin(a))))
        if self.section_deg is not None:
            a = math.radians(self.section_deg)
            for pen in (QPen(QColor(t["plot_bg"]), 3.4), QPen(QColor(t["text"]), 1.6, Qt.DashLine)):
                p.setPen(pen)
                p.drawLine(QPointF(X(-R * math.cos(a)), Y(-R * math.sin(a))),
                           QPointF(X(R * math.cos(a)), Y(R * math.sin(a))))
        # where the beam cone's rim meets the skin
        ring, bad = sc.ring_xyz(), sc.ring_outside()
        if ring is not None:
            pts = [QPointF(X(x), Y(y)) for x, y, _ in ring]
            for pen in (QPen(QColor(t["plot_bg"]), 4.4), None):
                for j in range(len(pts) - 1):
                    p.setPen(pen or QPen(QColor(t["danger" if (bad[j] or bad[j + 1]) else "text"]), 2.2))
                    p.drawLine(pts[j], pts[j + 1])
        # origin
        o = QPointF(X(0), Y(0))
        p.setPen(QPen(QColor(t["plot_bg"]), 3.5))
        p.drawLine(QPointF(o.x() - 6, o.y()), QPointF(o.x() + 6, o.y()))
        p.drawLine(QPointF(o.x(), o.y() - 6), QPointF(o.x(), o.y() + 6))
        p.setPen(QPen(QColor(t["text"]), 1.5))
        p.drawLine(QPointF(o.x() - 6, o.y()), QPointF(o.x() + 6, o.y()))
        p.drawLine(QPointF(o.x(), o.y() - 6), QPointF(o.x(), o.y() + 6))
        p.restore()
        p.setPen(QPen(QColor(t["axis"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(plot)
        # video labels just inside the plot's edge, at each video's image-right end (thinned like the compass)
        f = theme.ui_font(11, bold=True)
        fm = QFontMetricsF(f)
        shown: list[float] = []
        for az, text in sc.spokes:
            a = az % 360
            if any(min(abs(a - b), 360 - abs(a - b)) < 12 for b in shown):
                continue
            shown.append(a)
            r = math.radians(a)
            dx, dy = math.cos(r), math.sin(r)
            k = min(ext / max(abs(dx), 1e-9), ext / max(abs(dy), 1e-9))    # to the square's edge
            w = fm.horizontalAdvance(text)
            q = QPointF(X(k * dx) - (w / 2 + 8) * dx - w / 2 + 9 * dy, Y(k * dy) + 12 * dy + 4 + 9 * abs(dx))
            outlined_text(p, q, text, f, QColor(t["text"]), QColor(t["plot_bg"]), 3.0)
        # axes: ticks in mm, +x right, +y up
        p.setFont(theme.ui_font(10))
        for v in _ticks(-ext, ext, max(3, int(side / 70))):
            p.setPen(QPen(QColor(t["axis"]), 1))
            p.drawLine(QPointF(X(v), plot.bottom()), QPointF(X(v), plot.bottom() + 4))
            p.drawLine(QPointF(plot.left() - 4, Y(v)), QPointF(plot.left(), Y(v)))
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(X(v) - 24, plot.bottom() + 5, 48, 14), Qt.AlignCenter, _fmt(v))
            p.drawText(QRectF(0, Y(v) - 7, plot.left() - 7, 14), Qt.AlignRight | Qt.AlignVCenter, _fmt(v))
        p.setFont(theme.ui_font(11, bold=True))
        p.setPen(QColor(t["x"]))
        p.drawText(QRectF(plot.right() + 8, plot.bottom() + 5, 70, 14), Qt.AlignLeft | Qt.AlignVCenter, "+x  mm →")
        p.setPen(QColor(t["y"]))
        p.drawText(QRectF(plot.left() - 50, plot.top() - 30, 90, 16), Qt.AlignLeft | Qt.AlignVCenter, "↑ +y  mm")
        self._colorbar(p, QRectF(plot.right() + 20, plot.top(), 12, min(side, 220.0)), t)
        p.setFont(theme.ui_font(11))
        p.setPen(QColor(t["muted"]))
        cap = QRectF(plot.left() + 46, 2, self.width() - 8 - plot.left() - 46, 16)     # right of the "+y" label
        p.drawText(cap, Qt.AlignRight | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(self.caption(), Qt.ElideRight, cap.width()))
        p.drawText(QRectF(8, plot.bottom() + 22, self.width() - 16, 16), Qt.AlignHCenter | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(self.NOTE, Qt.ElideRight, self.width() - 16))
        p.end()

    def _colorbar(self, p: QPainter, r: QRectF, t: dict) -> None:
        lo, hi = self.scene.z_range
        bar = QImage(_LUT.reshape(256, 1, 3).copy().data, 1, 256, 3, QImage.Format_RGB888).copy()
        p.drawImage(r, bar)
        p.setPen(QPen(QColor(t["axis"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        p.setFont(theme.ui_font(10))
        for v in _ticks(lo, hi, max(2, int(r.height() / 44)), 2):
            y = r.top() + (v - lo) / max(hi - lo, 1e-9) * r.height()
            p.setPen(QPen(QColor(t["axis"]), 1))
            p.drawLine(QPointF(r.right(), y), QPointF(r.right() + 3, y))
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(r.right() + 6, y - 7, 40, 14), Qt.AlignLeft | Qt.AlignVCenter, _fmt(v))
        p.setPen(QColor(t["muted"]))
        p.drawText(QRectF(r.left() - 12, r.bottom() + 6, 70, 28), Qt.AlignLeft | Qt.AlignTop, "skin z, mm\n(deeper ↓)")


class SectionView(_View):
    """The two-speed volume cut by the vertical plane through the axis at azimuth `deg`: water above the skin
    line, tissue below; origin, array arc and the beam cone's rim rays. z downward, equal aspect."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.deg = 0.0                    # azimuth of the plot's right-hand side
        self.video: str | None = None     # set when the cut is a video's image plane, right = its image-right

    def set_azimuth(self, deg: float, video: str | None = None) -> None:
        self.deg, self.video = float(deg), video
        self.update()

    def ends(self) -> tuple[str, str]:
        """Captions of the plot's left and right ends."""
        if self.video:
            return "image-left", "image-right"
        return f"azimuth {(self.deg + 180.0) % 360.0:g}°", f"azimuth {self.deg % 360.0:g}°"

    def title(self) -> str:
        if self.video:
            return f"mm from the axis in the {self.video}'s image plane (azimuth {self.deg:g}° on the right)"
        return f"mm from the axis along azimuth {self.deg:g}°"

    def profile(self, n: int = 241) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(s, z, measured) along the cut; s in mm along (cos deg, sin deg)."""
        sc = self.scene
        s = np.linspace(-sc.half, sc.half, n)
        a = math.radians(self.deg)
        xs, ys = s * math.cos(a), s * math.sin(a)
        return s, sc.z_at(xs, ys), sc.measured_at(xs, ys)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        if self._empty(p):
            p.end()
            return
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        sc = self.scene
        half = max(sc.half, 1e-6)
        z0, z1 = -sc.depth_mm, max(sc.below_mm, 0.0)
        pad_b = max((z1 - z0) * 0.04, 2.0)                     # a little tissue below the origin stays visible
        area = QRectF(52, 30, self.width() - 52 - 16, self.height() - 30 - 36)
        s = min(area.width() / (2 * half), area.height() / (z1 + pad_b - z0))
        plot = QRectF(area.center().x() - half * s, area.top(), 2 * half * s, (z1 + pad_b - z0) * s)
        X = lambda v: plot.center().x() + v * s
        Z = lambda v: plot.top() + (v - z0) * s
        ss, zz, meas = self.profile()
        water, tissue = QColor(t["z"]), QColor(t["x"])
        water.setAlpha(60)
        tissue.setAlpha(70)
        p.save()
        p.setClipRect(plot)
        line = [QPointF(X(a), Z(b)) for a, b in zip(ss, zz)]
        p.setPen(Qt.NoPen)
        p.setBrush(water)
        p.drawPolygon(QPolygonF([plot.topLeft()] + line + [plot.topRight()]))
        p.setBrush(tissue)
        p.drawPolygon(QPolygonF([plot.bottomLeft()] + line + [plot.bottomRight()]))
        end = QColor(t["plot_bg"])                               # the volume ends at z = below_mm
        end.setAlpha(170)
        p.fillRect(QRectF(plot.left(), Z(z1), plot.width(), plot.bottom() - Z(z1)), end)
        # skin line: solid where measured, dashed where edge-held
        for on, style in ((True, Qt.SolidLine), (False, Qt.DashLine)):
            p.setPen(QPen(QColor(t["text"]), 2.0 if on else 1.4, style))
            run: list[QPointF] = []
            for q, m in zip(line, meas):
                if bool(m) == on:
                    run.append(q)
                else:
                    if len(run) > 1:
                        p.drawPolyline(QPolygonF(run))
                    run = [q] if run else []
            if len(run) > 1:
                p.drawPolyline(QPolygonF(run))
        # array arc and rim rays
        geo = QColor(t["y"])
        R = sc.depth_mm
        al = sc.alpha
        span = al if al is not None else math.asin(min(half / R, 0.95))
        th = np.linspace(-span, span, 61)
        p.setPen(QPen(geo, 2.4))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(X(R * math.sin(a)), Z(-R * math.cos(a))) for a in th]))
        if al is not None:
            p.setPen(QPen(geo, 1.5))
            for sg in (-1, 1):
                p.drawLine(QPointF(X(sg * R * math.sin(al)), Z(-R * math.cos(al))), QPointF(X(0), Z(0)))
        p.setPen(QPen(QColor(t["axis"]), 1, Qt.DashLine))
        p.drawLine(QPointF(X(0), plot.top()), QPointF(X(0), Z(0)))
        p.restore()
        o = QPointF(X(0), Z(0))
        p.setPen(QPen(QColor(t["text"]), 1.5))
        p.setBrush(QColor(t["plot_bg"]))
        p.drawEllipse(o, 4.5, 4.5)
        # direct labels (text ink; the fills carry identity)
        p.setFont(theme.ui_font(12, bold=True))
        p.setPen(QColor(t["text"]))
        fm = p.fontMetrics()
        wl, tl = f"water  {sc.c_above:g} m/s", f"tissue  {sc.c_below:g} m/s"
        under = ss <= ss[0] + (fm.horizontalAdvance(tl) + 16) / s       # the skin above / below the two labels
        z_hi, z_lo = float(zz[under].min()), float(zz[under].max())
        if Z(z_hi) - plot.top() > 44:
            p.drawText(QPointF(plot.left() + 8, max(plot.top() + 18, Z(z_hi) - 14)), wl)
        if plot.bottom() - Z(z_lo) > 52:
            p.drawText(QPointF(plot.left() + 8, min(Z(z_lo) + 24, plot.bottom() - 26)), tl)
        p.setFont(theme.ui_font(11))
        p.setPen(QColor(t["muted"]))
        if plot.right() - o.x() > fm.horizontalAdvance("origin") + 14:
            p.drawText(QPointF(o.x() + 8, o.y() - 6), "origin")
        p.drawText(QPointF(X(0) + 8, plot.top() + 14), "array")
        # frame and axes
        p.setPen(QPen(QColor(t["axis"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(plot)
        p.setFont(theme.ui_font(10))
        for v in _ticks(-half, half, max(3, int(plot.width() / 60))):
            p.setPen(QPen(QColor(t["axis"]), 1))
            p.drawLine(QPointF(X(v), plot.bottom()), QPointF(X(v), plot.bottom() + 4))
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(X(v) - 24, plot.bottom() + 5, 48, 14), Qt.AlignCenter, _fmt(v))
        for v in _ticks(z0, z1, max(3, int(plot.height() / 40))):
            p.setPen(QPen(QColor(t["axis"]), 1))
            p.drawLine(QPointF(plot.left() - 4, Z(v)), QPointF(plot.left(), Z(v)))
            p.setPen(QColor(t["muted"]))
            p.drawText(QRectF(0, Z(v) - 7, plot.left() - 7, 14), Qt.AlignRight | Qt.AlignVCenter, _fmt(v))
        p.setPen(QColor(t["muted"]))
        p.setFont(theme.ui_font(11))
        p.drawText(QRectF(8, plot.bottom() + 19, self.width() - 16, 15), Qt.AlignCenter,
                   p.fontMetrics().elidedText(self.title(), Qt.ElideRight, self.width() - 16))
        left, right = self.ends()
        f = theme.ui_font(11, bold=True)
        fm = QFontMetricsF(f)
        yb = plot.bottom() - 7
        outlined_text(p, QPointF(plot.left() + 6, yb), "← " + left, f, QColor(t["text"]), QColor(t["plot_bg"]), 3.0)
        outlined_text(p, QPointF(plot.right() - 6 - fm.horizontalAdvance(right + " →"), yb), right + " →", f,
                      QColor(t["text"]), QColor(t["plot_bg"]), 3.0)
        p.setFont(theme.ui_font(11, bold=True))
        p.setPen(QColor(t["z"]))
        p.drawText(QRectF(2, 8, 90, 16), Qt.AlignLeft | Qt.AlignVCenter, "z  mm ↓")
        p.setFont(theme.ui_font(11))
        p.setPen(QColor(t["muted"]))
        note = "skin line dashed: beyond the measured skin (edge held)" if not meas.all() else ""
        p.drawText(QRectF(100, 8, self.width() - 110, 16), Qt.AlignRight | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(note, Qt.ElideRight, self.width() - 110))
        p.end()


class Surface3D(_View):
    """Skin surface of one time step as a mesh (decimated), with the origin, the array rim and the beam cone.
    Drag rotates, wheel zooms, double-click resets (as view3d.Trajectory3D). Camera: surface_basis; from the
    array side its handedness is the height map's (+y counter-clockwise from +x)."""
    viewChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.az, self.el, self.zoom = DEFAULT_AZ3, DEFAULT_EL3, 1.0
        self._drag: QPointF | None = None
        self._mesh: tuple | None = None

    def set_view(self, az: float, el: float, zoom: float | None = None) -> None:
        self.az = (az + 180.0) % 360.0 - 180.0
        self.el = min(max(el, -EL_LIMIT), EL_LIMIT)
        if zoom is not None:
            self.zoom = min(max(zoom, 0.2), 20.0)
        self.viewChanged.emit()
        self.update()

    def reset_view(self) -> None:
        self.set_view(DEFAULT_AZ3, DEFAULT_EL3, 1.0)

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

    def _scene_changed(self) -> None:
        sc = self.scene
        self._mesh = None
        if sc is None:
            return
        nx, ny = len(sc.x_mm), len(sc.y_mm)

        def pick(n):
            st = max(1, math.ceil((n - 1) / MESH_CELLS))
            idx = list(range(0, n, st))
            return np.array(idx if idx[-1] == n - 1 else idx + [n - 1])
        ii, jj = pick(nx), pick(ny)
        Xg, Yg = np.meshgrid(sc.x_mm[ii], sc.y_mm[jj], indexing="ij")
        Zg = sc.height[np.ix_(ii, jj)].astype(float)
        Mg = sc.measured[np.ix_(ii, jj)]
        self._mesh = (np.stack([Xg, Yg, Zg], axis=-1), Mg)

    def mesh_shape(self) -> tuple[int, int]:
        return (0, 0) if self._mesh is None else self._mesh[0].shape[:2]

    def camera(self) -> tuple:
        """(basis rows right/up/toward, centre of the scene box, px per mm, box corners (8, 3), rim radius,
        rim z) for the current scene, view and widget size."""
        sc = self.scene
        V = self._mesh[0]
        al = sc.alpha
        R = sc.depth_mm
        rim_r = R * math.sin(al) if al is not None else 0.0
        rim_z = -R * math.cos(al) if al is not None else -R
        w = max(sc.half, rim_r)
        lo = np.array([-w, -w, min(-R, float(V[..., 2].min()))])
        hi = np.array([w, w, max(sc.below_mm, 0.0, float(V[..., 2].max()))])
        center = (lo + hi) / 2
        Bm = surface_basis(self.az, self.el)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        ext = np.abs((corners - center) @ Bm[:2].T).max(axis=0)
        scale = self.zoom * 0.92 * min((self.width() / 2 - 24) / max(ext[0], 1e-9),
                                       (self.height() / 2 - 24) / max(ext[1], 1e-9))
        return Bm, center, scale, corners, rim_r, rim_z

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """World points (..., 3) in mm -> (widget xy (N, 2), depth toward the viewer (N,))."""
        Bm, center, scale, *_ = self.camera()
        r = (np.asarray(pts, float) - center) @ Bm.T
        return (np.column_stack([self.width() / 2 + r[..., 0].ravel() * scale,
                                 self.height() / 2 + 4 - r[..., 1].ravel() * scale]), r[..., 2].ravel())

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        if self._empty(p) or self._mesh is None:
            p.end()
            return
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.tokens()
        sc = self.scene
        V, M = self._mesh
        al = sc.alpha
        R = sc.depth_mm
        Bm, center, scale, corners, rim_r, rim_z = self.camera()
        proj = self.project
        S = lambda q: QPointF(*proj(np.asarray(q, float)[None, :])[0][0])
        from_above = Bm[2][2] < 0                  # viewer on the transducer (z < 0) side of the skin
        grid, axis_c, muted = QColor(t["grid"]), QColor(t["axis"]), QColor(t["muted"])
        geo = QColor(t["y"])

        # bounding box (the far faces' edges only would need hidden-line logic: draw all, faint)
        p.setPen(QPen(grid, 1))
        for a in range(8):
            for b in range(a + 1, 8):
                if int(np.sum(corners[a] != corners[b])) == 1:
                    p.drawLine(S(corners[a]), S(corners[b]))

        def cone(part: str) -> None:
            """Beam geometry on one side of the skin: 'water' (z above the skin) or 'tissue'."""
            pen = QPen(geo, 1.4 if part == "water" else 1.0, Qt.SolidLine if part == "water" else Qt.DotLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            if al is not None:
                for a in np.radians(np.arange(0, 360, 30)):
                    dx, dy = math.cos(a), math.sin(a)
                    # the ray rho = -z tan(alpha): crosses the skin near z_skin(rho); split there
                    zz = np.linspace(rim_z, 0.0, 40)
                    rho = -zz * math.tan(al)
                    sk = sc.z_at(rho * dx, rho * dy)
                    in_water = zz < sk
                    sel = in_water if part == "water" else ~in_water
                    if sel.sum() < 2:
                        continue
                    seg = np.column_stack([rho * dx, rho * dy, zz])[sel]
                    xy, _ = proj(seg)
                    p.drawPolyline(QPolygonF([QPointF(a_, b_) for a_, b_ in xy]))
            if part == "water":
                th = np.radians(np.arange(0, 361, 6))
                if al is not None:
                    ring = np.column_stack([rim_r * np.cos(th), rim_r * np.sin(th), np.full(len(th), rim_z)])
                    xy, _ = proj(ring)
                    p.setPen(QPen(geo, 2.2))
                    p.drawPolyline(QPolygonF([QPointF(a_, b_) for a_, b_ in xy]))
                p.setPen(QPen(axis_c, 1, Qt.DashLine))
                p.drawLine(S([0, 0, -R]), S([0, 0, float(sc.z_at([0.0], [0.0])[0])]))
            else:
                p.setPen(QPen(axis_c, 1, Qt.DotLine))
                p.drawLine(S([0, 0, float(sc.z_at([0.0], [0.0])[0])]), S([0, 0, 0]))
                p.setPen(QPen(QColor(t["text"]), 1.5))
                p.setBrush(QColor(t["plot_bg"]))
                p.drawEllipse(S([0, 0, 0]), 4.5, 4.5)

        cone("tissue" if from_above else "water")
        # mesh: quads far to near, colour = skin z, edge-held cells dimmed
        xy, depth = proj(V)
        ni, nj = V.shape[:2]
        xy = xy.reshape(ni, nj, 2)
        depth = depth.reshape(ni, nj)
        zq = (V[:-1, :-1, 2] + V[1:, :-1, 2] + V[1:, 1:, 2] + V[:-1, 1:, 2]) / 4
        dq = (depth[:-1, :-1] + depth[1:, :-1] + depth[1:, 1:] + depth[:-1, 1:]) / 4
        mq = M[:-1, :-1] & M[1:, :-1] & M[1:, 1:] & M[:-1, 1:]
        zl, zh = sc.z_range
        bg = QColor(t["plot_bg"])
        edge = QColor(t["text"])
        edge.setAlpha(70)
        p.setPen(QPen(edge, 0.6))
        for flat in np.argsort(dq, axis=None):
            i, j = divmod(int(flat), nj - 1)
            c = ramp_color((zq[i, j] - zl) / max(zh - zl, 1e-9))
            if not mq[i, j]:
                c = QColor(int(0.4 * c.red() + 0.6 * bg.red()), int(0.4 * c.green() + 0.6 * bg.green()),
                           int(0.4 * c.blue() + 0.6 * bg.blue()))
            c.setAlpha(225)
            p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(*xy[i, j]), QPointF(*xy[i + 1, j]), QPointF(*xy[i + 1, j + 1]),
                                     QPointF(*xy[i, j + 1])]))
        # where the cone's rim meets the skin
        ring, bad = sc.ring_xyz(), sc.ring_outside()
        if ring is not None:
            rxy, _ = proj(ring)
            for j in range(len(rxy) - 1):
                p.setPen(QPen(QColor(t["danger" if (bad[j] or bad[j + 1]) else "text"]), 2.0))
                p.drawLine(QPointF(*rxy[j]), QPointF(*rxy[j + 1]))
        cone("water" if from_above else "tissue")
        # labels
        p.setFont(theme.ui_font(11))
        p.setPen(muted)
        q = S([0, 0, 0])
        p.drawText(QPointF(q.x() + 8, q.y() + 4), "origin")
        if al is not None:
            q = S([rim_r, 0, rim_z])
            p.drawText(QPointF(q.x() + 6, q.y() - 4), "array rim")
        self._triad(p, Bm, t)
        p.setFont(theme.ui_font(11))
        p.setPen(muted)
        p.drawText(QRectF(8, 4, self.width() - 16, 18), Qt.AlignRight | Qt.AlignVCenter,
                   "mm · skin seen from " + ("the array side" if from_above else "inside the tissue"))
        p.setFont(theme.ui_font(10))
        p.drawText(QRectF(8, self.height() - 18, self.width() - 16, 16), Qt.AlignRight | Qt.AlignVCenter,
                   "drag: rotate · scroll: zoom · double-click: reset")
        p.end()

    def _triad(self, p: QPainter, Bm: np.ndarray, t: dict) -> None:
        o = QPointF(34, self.height() - 34)
        for d, name in enumerate("xyz"):
            v = Bm[:2, d]
            end = QPointF(o.x() + 20 * v[0], o.y() - 20 * v[1])
            p.setPen(QPen(QColor(t[name]), 2))
            p.drawLine(o, end)
            p.setFont(theme.ui_font(10, bold=True))
            p.drawText(QPointF(end.x() + 2 * np.sign(v[0]) - 3, end.y() - 2 * np.sign(v[1]) + 4), name)
