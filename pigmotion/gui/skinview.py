"""Image overlays of the surface workflow, shared by the Segment and Origin canvases: the skin line and the
beam geometry (rotation axis, origin, array arc, rim rays). All inputs are full-res image pixels.

Geometry (surface.py): the array is on a sphere of radius depth_mm about the origin, so in an image plane it
is the arc of radius R = depth_mm / mm_per_px above the origin; the rim rays leave the origin at the half-angle
alpha = asin(aperture / (2 depth)) either side of the axis and end on that arc.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF

from ..session import Session
from . import theme
from .imageview import ImageView, marker, outlined_text

__all__ = ["Beam", "beam_of", "draw_skin_line", "draw_beam", "ARC_ONLY_DEG"]

ARC_ONLY_DEG = 20.0      # half-angle of the array arc drawn while no aperture is entered


@dataclass
class Beam:
    origin: tuple[float, float]          # (ox, oy) px
    radius_px: float | None = None       # depth_mm / mm_per_px; None without a scale
    alpha_deg: float | None = None       # rim half-angle; None without an aperture

    def rim(self) -> tuple[QPointF, QPointF] | None:
        """Left and right ends of the array arc (the array rim) in px."""
        if self.radius_px is None or self.alpha_deg is None:
            return None
        a = math.radians(self.alpha_deg)
        dx, dy = self.radius_px * math.sin(a), self.radius_px * math.cos(a)
        ox, oy = self.origin
        return QPointF(ox - dx, oy - dy), QPointF(ox + dx, oy - dy)

    def top(self) -> float | None:
        """Image row of the array apex (the arc's highest point)."""
        return None if self.radius_px is None else self.origin[1] - self.radius_px


def beam_of(session: Session) -> Beam | None:
    """What can be drawn of the beam geometry: None without an origin."""
    if session.origin is None:
        return None
    m, vol = session.scale.mm_per_px, session.volume
    b = Beam(origin=session.origin)
    if m and vol.depth_mm and vol.depth_mm > 0:
        b.radius_px = vol.depth_mm / m
        if vol.aperture_mm and 0 < vol.aperture_mm < 2 * vol.depth_mm:
            b.alpha_deg = math.degrees(math.asin(vol.aperture_mm / (2 * vol.depth_mm)))
    return b


def _stroke(p: QPainter, path: QPainterPath, color: QColor, width: float, style=Qt.SolidLine) -> None:
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 190), width + 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(path)
    p.setPen(QPen(color, width, style, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(path)


def draw_skin_line(p: QPainter, view: ImageView, points, color: QColor, width: float = 2.2) -> None:
    """Polyline through the control points: bright stroke on a dark halo, legible on speckle and on black."""
    if len(points) < 2:
        return
    path = QPainterPath()
    path.addPolygon(QPolygonF([view.to_widget(QPointF(q[0], q[1]) if not isinstance(q, QPointF) else q)
                               for q in points]))
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    _stroke(p, path, color, width)
    p.restore()


def draw_beam(p: QPainter, view: ImageView, beam: Beam, rays: bool = True, arc: bool = True,
              label: bool = False) -> None:
    """Rotation axis (dashed), origin marker, and with a scale the array arc; with an aperture the two rim
    rays from the arc's ends to the origin."""
    ox, oy = beam.origin
    o = view.to_widget(QPointF(ox, oy))
    h = view.image_size().height()
    geo = QColor(theme.OVERLAY["hidden"])           # lavender: neither the auto (cyan) nor the pinned (yellow) line
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    top = min(0.0, beam.top()) if (arc and beam.top() is not None) else 0.0
    axis = QPainterPath(view.to_widget(QPointF(ox, top)))
    axis.lineTo(view.to_widget(QPointF(ox, h)))
    _stroke(p, axis, QColor(255, 255, 255, 215), 1.2, Qt.DashLine)
    rim = beam.rim()
    if rays and rim is not None:
        for q in rim:
            ray = QPainterPath(o)
            ray.lineTo(view.to_widget(q))
            _stroke(p, ray, geo, 1.6)
    if arc and beam.radius_px is not None:
        r = beam.radius_px * view.scale()
        half = beam.alpha_deg if beam.alpha_deg is not None else ARC_ONLY_DEG
        rect = QRectF(o.x() - r, o.y() - r, 2 * r, 2 * r)
        path = QPainterPath()
        path.arcMoveTo(rect, 90 - half)
        path.arcTo(rect, 90 - half, 2 * half)
        _stroke(p, path, geo, 2.4)
        if label:
            apex = view.to_widget(QPointF(ox, beam.top()))
            outlined_text(p, QPointF(apex.x() + 10, apex.y() + 18), "array", theme.ui_font(12, bold=True), geo)
    marker(p, o, 7, geo)
    if label:
        outlined_text(p, QPointF(o.x() + 14, o.y() - 10), "origin", theme.ui_font(12, bold=True), geo)
    p.restore()
