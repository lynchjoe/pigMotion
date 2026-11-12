"""Zoomable/pannable frame view in full-resolution image coordinates, plus overlay drawing helpers.

The displayed QImage may be a low-res thumbnail; it is always drawn into the
full-res rect so overlays (in full-res pixels) stay put when the sharp frame arrives.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QWidget

from . import theme

__all__ = ["ImageView", "outlined_text", "marker", "pill"]


def outlined_text(p: QPainter, pos: QPointF, text: str, font: QFont, fg: QColor | None = None,
                  outline: QColor | None = None, width: float = 3.0) -> QRectF:
    """Text at baseline-left pos with a dark halo; returns its bounding rect."""
    path = QPainterPath()
    path.addText(pos, font, text)
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.strokePath(path, QPen(outline or QColor(0, 0, 0, 220), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.fillPath(path, fg or QColor(OV("text")))
    p.restore()
    return path.boundingRect()


def OV(k: str) -> str:
    return theme.OVERLAY[k]


def marker(p: QPainter, c: QPointF, r: float = 7.0, color: QColor | None = None, alpha: int = 255,
           style: str = "ring", dashed: bool = False) -> None:
    """Outlined marker legible on black and bright speckle: dark halo, bright stroke, centre dot."""
    col = QColor(color or QColor(OV("mark")))
    col.setAlpha(alpha)
    halo = QColor(0, 0, 0, int(200 * alpha / 255))
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(Qt.NoBrush)
    for pen in (QPen(halo, 4.5), QPen(col, 2.0, Qt.DashLine if dashed else Qt.SolidLine)):
        p.setPen(pen)
        if style == "ring":
            p.drawEllipse(c, r, r)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.drawLine(QPointF(c.x() + dx * (r + 3), c.y() + dy * (r + 3)),
                       QPointF(c.x() + dx * (r + 8), c.y() + dy * (r + 8)))
    p.setPen(QPen(halo, 1.2))
    p.setBrush(col)
    p.drawEllipse(c, 2.2, 2.2)
    p.restore()


def pill(p: QPainter, rect: QRectF, text: str, font: QFont, fg: QColor | None = None,
         bg: QColor | None = None) -> None:
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(bg or QColor(0, 0, 0, 180))
    p.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
    p.setPen(fg or QColor("white"))
    p.setFont(font)
    p.drawText(rect, Qt.AlignCenter, text)
    p.restore()


def pill_rect(font: QFont, text: str, x: float, y: float, padx: float = 10, h: float = 26) -> QRectF:
    w = QFontMetricsF(font).horizontalAdvance(text) + 2 * padx
    return QRectF(x, y, w, h)


class ImageView(QWidget):
    """Frame display with wheel/pinch zoom about the cursor and right/middle/space-drag pan.

    Subclasses override on_press/on_move/on_release (image coords) and paint_overlay.
    """
    viewChanged = Signal()
    MAX_ZOOM = 16.0
    STRIP = 34        # caption/zoom strip height above the image area

    def __init__(self, parent=None, left_pans: bool = False):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumSize(320, 240)
        self.left_pans = left_pans
        self._pix: QPixmap | None = None
        self._img: QImage | None = None
        self._full = QSize(0, 0)
        self._low_res = False
        self._fit = True
        self._scale = 1.0
        self._offset = QPointF(0, 0)
        self._pan_from: QPointF | None = None
        self._space = False
        self.caption = ""
        self.caption_right = ""
        self.placeholder = "No frame"
        self.mouse_img: QPointF | None = None
        self._tools = QWidget(self)
        lay = QHBoxLayout(self._tools)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._zoom_lbl = QLabel("", self._tools)
        self._zoom_lbl.setStyleSheet("color: white; background: rgba(0,0,0,150); border-radius: 6px; padding: 3px 7px;")
        lay.addWidget(self._zoom_lbl)
        for name, tip, fn in (("zoom_out", "Zoom out", lambda: self.zoom_by(1 / 1.4)),
                              ("fit", "Fit to view (double-click)", self.fit_view),
                              ("zoom_in", "Zoom in (scroll)", lambda: self.zoom_by(1.4))):
            b = QToolButton(self._tools)
            b.setProperty("overlay", True)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.setFixedSize(28, 28)
            b.setIcon(_white_icon(name))  # overlay buttons are white-on-black in both themes
            b.clicked.connect(fn)
            lay.addWidget(b)
        theme.manager().changed.connect(self.update)
        self.grabGesture(Qt.PinchGesture)

    # -- image ------------------------------------------------------------
    def set_image(self, img: QImage | None, full_size: QSize | None = None) -> None:
        """img drawn into a full_size rect (defaults to img size). Pass a thumbnail + full size for a preview."""
        self._img = img
        if img is None or img.isNull():
            self._pix = None
            self._img = None
        else:
            self._pix = QPixmap.fromImage(img)
        full = full_size or (img.size() if img is not None else QSize(0, 0))
        changed = full != self._full
        self._full = full
        self._low_res = img is not None and full_size is not None and img.width() < full.width()
        if changed and self._fit:
            self._apply_fit()
        self.update()

    def full_image(self) -> QImage | None:
        return None if self._low_res else self._img

    def image_size(self) -> QSize:
        return self._full

    @property
    def low_res(self) -> bool:
        return self._low_res

    # -- view transform ---------------------------------------------------
    # Image coordinates are continuous: pixel (i, j) covers [i, i+1) x [j, j+1), its centre is (i+.5, j+.5).
    def view_rect(self) -> QRectF:
        """Where image pixels may be drawn: everything below the caption strip."""
        return QRectF(0, self.STRIP, self.width(), max(1, self.height() - self.STRIP))

    def to_widget(self, p: QPointF) -> QPointF:
        return QPointF(self._offset.x() + p.x() * self._scale, self._offset.y() + p.y() * self._scale)

    def to_image(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self._offset.x()) / self._scale, (p.y() - self._offset.y()) / self._scale)

    def in_image(self, p: QPointF) -> bool:
        return 0 <= p.x() < self._full.width() and 0 <= p.y() < self._full.height()

    def clamp_point(self, p: QPointF) -> QPointF:
        """Clamp to [0, W) x [0, H) (same convention as in_image)."""
        e = 1e-3
        return QPointF(min(max(p.x(), 0.0), self._full.width() - e), min(max(p.y(), 0.0), self._full.height() - e))

    def scale(self) -> float:
        return self._scale

    def fit_scale(self) -> float:
        if self._full.isEmpty():
            return 1.0
        v = self.view_rect()
        return min(v.width() / self._full.width(), v.height() / self._full.height())

    def fit_view(self) -> None:
        self._fit = True
        self._apply_fit()
        self.update()

    def _apply_fit(self) -> None:
        if self._full.isEmpty():
            return
        s = self.fit_scale()
        v = self.view_rect()
        self._scale = s
        self._offset = QPointF(v.left() + (v.width() - self._full.width() * s) / 2,
                               v.top() + (v.height() - self._full.height() * s) / 2)
        self._update_zoom_label()
        self.viewChanged.emit()

    def zoom_by(self, f: float, about: QPointF | None = None) -> None:
        if self._full.isEmpty():
            return
        about = about or self.view_rect().center()
        fs = self.fit_scale()
        new = min(max(self._scale * f, fs * 0.5), max(fs, 1.0) * self.MAX_ZOOM)
        ip = self.to_image(about)
        self._scale = new
        self._offset = QPointF(about.x() - ip.x() * new, about.y() - ip.y() * new)
        self._fit = False
        self._clamp()
        self._update_zoom_label()
        self.viewChanged.emit()
        self.update()

    def set_view(self, scale: float, center_img: QPointF) -> None:
        """Zoom so that center_img is at the view centre (used to keep zoom across frames)."""
        c = self.view_rect().center()
        self._scale = scale
        self._offset = QPointF(c.x() - center_img.x() * scale, c.y() - center_img.y() * scale)
        self._fit = False
        self._clamp()
        self._update_zoom_label()
        self.update()

    def _clamp(self) -> None:
        # keep at least a third of the view covered by image
        v = self.view_rect()
        w, h = self._full.width() * self._scale, self._full.height() * self._scale
        mx, my = v.width() / 3, v.height() / 3
        x = min(max(self._offset.x(), v.left() + mx - w), v.right() - mx)
        y = min(max(self._offset.y(), v.top() + my - h), v.bottom() - my)
        self._offset = QPointF(x, y)

    def _update_zoom_label(self) -> None:
        fs = self.fit_scale()
        self._zoom_lbl.setText("Fit" if self._fit else f"{self._scale / fs:.1f}×")
        self._tools.adjustSize()
        self._tools.move(self.width() - self._tools.width() - 6, (self.STRIP - self._tools.height()) // 2)

    # -- events -----------------------------------------------------------
    def resizeEvent(self, e) -> None:
        if self._fit:
            self._apply_fit()
        else:
            self._clamp()
        self._update_zoom_label()
        super().resizeEvent(e)

    def wheelEvent(self, e) -> None:
        d = e.angleDelta().y() or e.angleDelta().x()
        if d:
            self.zoom_by(1.0015 ** d, e.position())
        e.accept()

    def event(self, e) -> bool:
        if e.type() == QEvent.Gesture:
            g = e.gesture(Qt.PinchGesture)
            if g is not None:
                self.zoom_by(g.scaleFactor(), self.mapFromGlobal(g.centerPoint().toPoint()).toPointF())
                return True
        if e.type() == QEvent.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:
            self.zoom_by(1 + e.value(), e.position())
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Space and not self.left_pans:
            if not e.isAutoRepeat():
                self._space = True
                self.setCursor(Qt.OpenHandCursor)
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:
        if e.key() == Qt.Key_Space and not e.isAutoRepeat() and self._space:
            self._reset_space()
            return
        super().keyReleaseEvent(e)

    def _reset_space(self) -> None:
        self._space = False
        self._pan_from = None
        self.setCursor(self.default_cursor())

    def focusOutEvent(self, e) -> None:
        # a Space release delivered elsewhere would otherwise leave left-click stuck in pan mode
        if self._space:
            self._reset_space()
        super().focusOutEvent(e)

    def hideEvent(self, e) -> None:
        if self._space:
            self._reset_space()
        super().hideEvent(e)

    def _starts_pan(self, e) -> bool:
        b = e.button()
        return b in (Qt.MiddleButton, Qt.RightButton) or (b == Qt.LeftButton and (self._space or self.left_pans))

    def mousePressEvent(self, e) -> None:
        if e.position().y() < self.STRIP:      # caption strip: no image interaction
            return
        if self._starts_pan(e):
            self._pan_from = e.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        self.on_press(self.to_image(e.position()), e)

    def mouseMoveEvent(self, e) -> None:
        in_view = e.position().y() >= self.STRIP
        self.mouse_img = self.to_image(e.position()) if in_view else None
        if self._pan_from is not None:
            d = e.position() - self._pan_from
            self._pan_from = e.position()
            self._offset += d
            self._fit = False
            self._clamp()
            self._update_zoom_label()
            self.viewChanged.emit()
            self.update()
            return
        self.on_move(self.to_image(e.position()), e)

    def mouseReleaseEvent(self, e) -> None:
        if self._pan_from is not None:
            self._pan_from = None
            self.setCursor(Qt.OpenHandCursor if self._space else self.default_cursor())
            return
        self.on_release(self.to_image(e.position()), e)

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.left_pans:
            self.fit_view()
        else:
            # Qt turns a fast second click into a double-click event: treat it as a normal press
            self.mousePressEvent(e)

    def leaveEvent(self, e) -> None:
        self.mouse_img = None
        self.update()

    def default_cursor(self):
        return Qt.OpenHandCursor if self.left_pans else Qt.ArrowCursor

    # subclass hooks (image coordinates)
    def on_press(self, p: QPointF, e) -> None: ...
    def on_move(self, p: QPointF, e) -> None: ...
    def on_release(self, p: QPointF, e) -> None: ...
    def paint_overlay(self, p: QPainter) -> None: ...

    def strip_reserve(self) -> float:
        """Width a subclass draws at the right of the caption strip (the caption is elided before it)."""
        return 0.0

    # -- painting ---------------------------------------------------------
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        v = self.view_rect()
        p.fillRect(self.rect(), theme.color("viewer_bg"))
        p.save()
        p.setClipRect(v)
        if self._pix is not None:
            target = QRectF(self._offset.x(), self._offset.y(), self._full.width() * self._scale,
                            self._full.height() * self._scale)
            # nearest-neighbour when zoomed in so single pixels stay visible
            p.setRenderHint(QPainter.SmoothPixmapTransform, self._low_res or self._scale < 2.0)
            p.drawPixmap(target, self._pix, QRectF(self._pix.rect()))
            self.paint_overlay(p)
        else:
            p.setPen(QColor(255, 255, 255, 150))
            p.setFont(theme.ui_font(14))
            p.drawText(v, Qt.AlignCenter | Qt.TextWordWrap, self.placeholder)
        p.restore()
        # caption strip: never covers image pixels
        strip = QRectF(0, 0, self.width(), self.STRIP)
        p.fillRect(strip, QColor(theme.OVERLAY["strip"]))
        p.fillRect(QRectF(0, self.STRIP - 1, self.width(), 1), QColor(255, 255, 255, 30))
        f = theme.ui_font(13, bold=True)
        right = self._tools.x() - 10 - self.strip_reserve()
        x = 12.0
        status = "decoding…" if (self._pix is not None and self._low_res) else ""
        fs = theme.ui_font(12)
        sw = QFontMetricsF(fs).horizontalAdvance(status) + 14 if status else 0
        if self.caption:
            avail = max(20.0, right - x - sw)
            cap = QFontMetricsF(f).elidedText(self.caption, Qt.ElideMiddle, avail)
            p.setFont(f)
            p.setPen(QColor("white"))
            p.drawText(QRectF(x, 0, avail, self.STRIP), Qt.AlignLeft | Qt.AlignVCenter, cap)
            x += QFontMetricsF(f).horizontalAdvance(cap) + 14
        if status:
            p.setFont(fs)
            p.setPen(QColor(255, 255, 255, 170))
            p.drawText(QRectF(x, 0, sw, self.STRIP), Qt.AlignLeft | Qt.AlignVCenter, status)
        p.end()


def _white_icon(name: str):
    from PySide6.QtGui import QIcon
    from .icons import _draw
    ic = QIcon()
    for dpr in (1, 2):
        pm = QPixmap(24 * dpr, 24 * dpr)
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        _draw(name, p, QColor("white"))
        p.end()
        ic.addPixmap(pm)
    return ic
