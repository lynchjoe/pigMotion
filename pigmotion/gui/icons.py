"""Small vector icons painted with QPainter in the current theme colour (no image files)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

from . import theme

__all__ = ["icon", "ThemedIcons"]


def _tri(p: QPainter, x: float, y: float, w: float, h: float, left: bool) -> None:
    pts = [QPointF(x + w, y), QPointF(x + w, y + h), QPointF(x, y + h / 2)] if left else \
          [QPointF(x, y), QPointF(x, y + h), QPointF(x + w, y + h / 2)]
    p.drawPolygon(QPolygonF(pts))


def _draw(name: str, p: QPainter, c: QColor) -> None:
    # 24x24 design grid
    p.setBrush(c)
    pen = QPen(c, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(Qt.NoPen)
    if name == "play":
        _tri(p, 7, 5, 12, 14, False)
    elif name == "pause":
        p.drawRoundedRect(QRectF(6.5, 5, 4, 14), 1, 1)
        p.drawRoundedRect(QRectF(13.5, 5, 4, 14), 1, 1)
    elif name == "step_back":
        _tri(p, 8, 6, 10, 12, True)
        p.drawRect(QRectF(5, 6, 2.2, 12))
    elif name == "step_fwd":
        _tri(p, 6, 6, 10, 12, False)
        p.drawRect(QRectF(16.8, 6, 2.2, 12))
    elif name == "jump_back":
        _tri(p, 3, 6, 9, 12, True)
        _tri(p, 12, 6, 9, 12, True)
    elif name == "jump_fwd":
        _tri(p, 3, 6, 9, 12, False)
        _tri(p, 12, 6, 9, 12, False)
    elif name == "to_start":
        p.drawRect(QRectF(4, 6, 2.2, 12))
        _tri(p, 7, 6, 7, 12, True)
        _tri(p, 13, 6, 7, 12, True)
    elif name == "to_end":
        _tri(p, 4, 6, 7, 12, False)
        _tri(p, 10, 6, 7, 12, False)
        p.drawRect(QRectF(17.8, 6, 2.2, 12))
    elif name in ("zoom_in", "zoom_out"):
        p.setPen(pen)
        p.drawLine(QPointF(6, 12), QPointF(18, 12))
        if name == "zoom_in":
            p.drawLine(QPointF(12, 6), QPointF(12, 18))
    elif name == "fit":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            cx, cy = 12 - sx * 7, 12 - sy * 7
            path = QPainterPath(QPointF(cx, cy + sy * 4))
            path.lineTo(cx, cy)
            path.lineTo(cx + sx * 4, cy)
            p.drawPath(path)
    elif name == "sun":
        p.drawEllipse(QPointF(12, 12), 4.2, 4.2)
        p.setPen(pen)
        import math
        for a in range(0, 360, 45):
            r = math.radians(a)
            p.drawLine(QPointF(12 + 7 * math.cos(r), 12 + 7 * math.sin(r)),
                       QPointF(12 + 9.3 * math.cos(r), 12 + 9.3 * math.sin(r)))
    elif name == "moon":
        path = QPainterPath()
        path.addEllipse(QPointF(12, 12), 8, 8)
        cut = QPainterPath()
        cut.addEllipse(QPointF(16.5, 8.5), 7, 7)
        p.drawPath(path.subtracted(cut))
    elif name == "undo":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(7, 10))
        path.cubicTo(QPointF(12, 5.5), QPointF(20, 7), QPointF(19, 14))
        path.cubicTo(QPointF(18.5, 17), QPointF(16, 18.5), QPointF(13, 18.5))
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(4, 6), QPointF(11, 8.5), QPointF(5.5, 13.5)]))
    elif name == "prev":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(14, 6), QPointF(8, 12), QPointF(14, 18)]))
    elif name == "next":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(10, 6), QPointF(16, 12), QPointF(10, 18)]))
    elif name == "add":
        p.setPen(pen)
        p.drawLine(QPointF(5, 12), QPointF(19, 12))
        p.drawLine(QPointF(12, 5), QPointF(12, 19))
    elif name == "remove":
        p.setPen(pen)
        p.drawLine(QPointF(6, 6), QPointF(18, 18))
        p.drawLine(QPointF(18, 6), QPointF(6, 18))
    elif name == "flag":
        p.setPen(pen)
        p.drawLine(QPointF(6, 4), QPointF(6, 20))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(7, 4.5), QPointF(18, 7.5), QPointF(7, 11.5)]))
    elif name == "skip":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(6, 6), QPointF(12, 12), QPointF(6, 18)]))
        p.drawPolyline(QPolygonF([QPointF(12, 6), QPointF(18, 12), QPointF(12, 18)]))


_CACHE: dict[tuple, QIcon] = {}


def icon(name: str, color_key: str = "text", size: int = 24) -> QIcon:
    key = (name, theme.tokens().get(color_key) or color_key, theme.tokens()["faint"], size)
    if key not in _CACHE:
        _CACHE[key] = _render(name, color_key, size)
    return _CACHE[key]


def _render(name: str, color_key: str, size: int) -> QIcon:
    ic = QIcon()
    for dpr in (1, 2):
        for mode, key in ((QIcon.Normal, color_key), (QIcon.Disabled, "faint")):
            pm = QPixmap(size * dpr, size * dpr)
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.scale(size / 24, size / 24)
            _draw(name, p, theme.color(key))
            p.end()
            ic.addPixmap(pm, mode)
    return ic


class ThemedIcons:
    """Keeps (widget, icon name, colour key) bindings and repaints them on theme change."""

    def __init__(self):
        self._items: list[tuple] = []
        theme.manager().changed.connect(self.refresh)

    def bind(self, widget, name: str, color_key: str = "text"):
        self._items.append((widget, name, color_key))
        widget.setIcon(icon(name, color_key))
        return widget

    def set(self, widget, name: str, color_key: str = "text") -> None:
        self._items = [it for it in self._items if it[0] is not widget]
        self.bind(widget, name, color_key)

    def refresh(self) -> None:
        for w, n, k in self._items:
            try:
                w.setIcon(icon(n, k))
            except RuntimeError:  # widget deleted
                pass
