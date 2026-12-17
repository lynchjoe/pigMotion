"""Stage 6: click two points on the depth scale bar and enter their real distance -> mm/px."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QVBoxLayout, QWidget

from ...session import Stage
from .. import theme
from ..imageview import ImageView, marker, outlined_text
from ..widgets import button, card, label, scroll_column
from .base import Page

HIT_PX = 14
LOUPE_R = 70
LOUPE_ZOOM = 4.0
PLAUSIBLE_MM_PER_PX = (0.03, 1.0)   # clinical B-mode at 1-2k px image height


class ScaleCanvas(ImageView):
    """Two draggable endpoints with a magnifier loupe. Shift keeps the segment vertical/horizontal."""
    pointsChanged = Signal()
    ignoredClick = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.p1: QPointF | None = None
        self.p2: QPointF | None = None
        self._drag: str | None = None
        self.setCursor(Qt.CrossCursor)

    def default_cursor(self):
        return Qt.CrossCursor

    def _hit(self, p: QPointF) -> str | None:
        w = self.to_widget(p)
        best = None
        for name in ("p1", "p2"):
            q = getattr(self, name)
            if q is not None:
                d = math.dist((w.x(), w.y()), (self.to_widget(q).x(), self.to_widget(q).y()))
                if d <= HIT_PX and (best is None or d < best[0]):
                    best = (d, name)
        return best[1] if best else None

    def _constrain(self, p: QPointF, e) -> QPointF:
        p = self.clamp_point(p)
        other = self.p1 if self._drag == "p2" else self.p2
        if other is not None and e.modifiers() & Qt.ShiftModifier:
            if abs(p.x() - other.x()) < abs(p.y() - other.y()):
                p = QPointF(other.x(), p.y())
            else:
                p = QPointF(p.x(), other.y())
        return p

    def on_press(self, p, e) -> None:
        if e.button() != Qt.LeftButton or not self.in_image(p):
            return
        hit = self._hit(p)
        if hit:
            self._drag = hit
        elif self.p1 is None:
            self.p1 = self.clamp_point(p)
            self._drag = "p1"
        elif self.p2 is None:
            self._drag = "p2"
            self.p2 = self._constrain(p, e)
        else:   # D10: a stray third click never wipes a calibration; only "Clear points" restarts
            self.ignoredClick.emit()
        self.update()

    def on_move(self, p, e) -> None:
        if self._drag:
            setattr(self, self._drag, self._constrain(p, e))
        elif not self._space:
            self.setCursor(Qt.OpenHandCursor if self._hit(p) else Qt.CrossCursor)
        self.update()

    def on_release(self, p, e) -> None:
        if self._drag:
            self._drag = None
            self.pointsChanged.emit()

    def paint_overlay(self, p: QPainter) -> None:
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        mark = QColor(theme.OVERLAY["mark"])
        if self.p1 is not None and self.p2 is not None:
            a, b = self.to_widget(self.p1), self.to_widget(self.p2)
            for pen in (QPen(QColor(0, 0, 0, 200), 5), QPen(mark, 2)):
                p.setPen(pen)
                p.drawLine(a, b)
            d = math.dist((self.p1.x(), self.p1.y()), (self.p2.x(), self.p2.y()))
            txt, f = f"{d:.1f} px", theme.ui_font(13, bold=True)
            tw = QFontMetricsF(f).horizontalAdvance(txt)
            mx = (a.x() + b.x()) / 2
            x = mx + 14 if mx + 14 + tw < self.width() - 8 else mx - 14 - tw   # keep inside the view
            v = self.view_rect()
            y = min(max((a.y() + b.y()) / 2 + 5, v.top() + 18), v.bottom() - 6)
            outlined_text(p, QPointF(max(x, 6), y), txt, f)
        for name, q in (("1", self.p1), ("2", self.p2)):
            if q is not None:
                w = self.to_widget(q)
                marker(p, w, 6)
                outlined_text(p, QPointF(w.x() - 22, w.y() - 10), name, theme.ui_font(12, bold=True))
        p.restore()
        self._loupe(p)

    def _loupe(self, p: QPainter) -> None:
        img = self.full_image()
        m = self.mouse_img
        if img is None or m is None or not self.in_image(m) or self._pan_from is not None:
            return
        c = self.to_widget(m)
        # loupe beside the cursor (left, or right near the left edge), kept inside the view vertically
        off = LOUPE_R + 28
        cx = c.x() - off if c.x() - off - LOUPE_R > 0 else c.x() + off
        v = self.view_rect()
        cy = min(max(c.y(), v.top() + LOUPE_R + 4), v.bottom() - LOUPE_R - 4)
        center = QPointF(cx, cy)
        z = max(LOUPE_ZOOM, self.scale() * 2.5)       # loupe px per image px
        half = LOUPE_R / z
        src = QRectF(m.x() - half, m.y() - half, 2 * half, 2 * half)
        dst = QRectF(cx - LOUPE_R, cy - LOUPE_R, 2 * LOUPE_R, 2 * LOUPE_R)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        clip = QPainterPath()
        clip.addEllipse(center, LOUPE_R, LOUPE_R)
        p.setClipPath(clip)
        p.fillRect(dst, QColor("black"))
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(dst, img, src)
        tow = lambda q: QPointF(cx + (q.x() - m.x()) * z, cy + (q.y() - m.y()) * z)
        if self.p1 is not None and self.p2 is not None:
            for pen in (QPen(QColor(0, 0, 0, 200), 4), QPen(QColor(theme.OVERLAY["mark"]), 1.5)):
                p.setPen(pen)
                p.drawLine(tow(self.p1), tow(self.p2))
        for q in (self.p1, self.p2):
            if q is not None:
                marker(p, tow(q), 5)
        for pen in (QPen(QColor(0, 0, 0, 170), 3), QPen(QColor(255, 255, 255, 220), 1)):
            p.setPen(pen)
            p.drawLine(QPointF(cx - 14, cy), QPointF(cx - 4, cy))
            p.drawLine(QPointF(cx + 4, cy), QPointF(cx + 14, cy))
            p.drawLine(QPointF(cx, cy - 14), QPointF(cx, cy - 4))
            p.drawLine(QPointF(cx, cy + 4), QPointF(cx, cy + 14))
        p.setClipping(False)
        p.setPen(QPen(QColor(0, 0, 0, 220), 4))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(center, LOUPE_R, LOUPE_R)
        p.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
        p.drawEllipse(center, LOUPE_R, LOUPE_R)
        p.restore()


class ScalePage(Page):
    stage = Stage.SCALE
    instruction_text = ("Click two points on the depth scale bar (e.g. the 0 and 10 cm ticks), "
                        "then enter their real distance. Shift keeps the line vertical.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        ctrl.frames.frameReady.connect(self._on_frame)
        self._want: tuple[str, int] | None = None
        self._vid: int | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = ScaleCanvas()
        self.canvas.pointsChanged.connect(self._points_changed)
        self.canvas.ignoredClick.connect(lambda: self.ctrl.message.emit(
            "Both points are set: drag a point to move it, or Clear points to start over"))
        root.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        side.setSpacing(10)
        c, lay = card("Calibration frame")
        self.video_combo = QComboBox()
        self.video_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.video_combo.setMinimumContentsLength(12)
        self.video_combo.activated.connect(self._video_changed)
        lay.addWidget(self.video_combo)
        lay.addWidget(label("The scale bar is the same in every video; any one will do.", "small", wrap=True))
        side.addWidget(c)
        c, lay = card("Real distance")
        row = QHBoxLayout()
        self.dist = QDoubleSpinBox()
        self.dist.setRange(0.0, 10000)
        self.dist.setDecimals(2)
        self.dist.setSpecialValueText("enter…")
        self.dist.setMinimumWidth(110)
        self.dist.valueChanged.connect(self._dist_changed)
        self.unit = QComboBox()
        self.unit.addItems(["cm", "mm"])
        self.unit.setCurrentText(QSettings().value("scale_unit", "cm"))
        self.unit.currentTextChanged.connect(self._unit_changed)
        row.addWidget(self.dist, 1)
        row.addWidget(self.unit)
        lay.addLayout(row)
        lay.addWidget(label("Between point 1 and point 2. The bar is labelled in cm.", "small", wrap=True))
        side.addWidget(c)
        c, lay = card("Result")
        self.pts_lbl = label("", "small", wrap=True)
        self.px_lbl = label("", "muted")
        self.res_lbl = label("", "h1")
        self.res_sub = label("", "small", wrap=True)
        self.plaus_lbl = label("", "warn", wrap=True)
        for w in (self.pts_lbl, self.px_lbl, self.res_lbl, self.res_sub, self.plaus_lbl):
            lay.addWidget(w)
        self.clear_btn = button("Clear points")
        self.clear_btn.clicked.connect(self._clear)
        lay.addWidget(self.clear_btn)
        side.addWidget(c)
        side.addStretch(1)
        side.addWidget(label("Scroll to zoom for precision · right-drag or Space-drag to pan · the loupe "
                             "magnifies under the cursor", "small", wrap=True))
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 320))

    # -- state --------------------------------------------------------------
    def enter(self) -> None:
        s = self.s
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        for i, v in enumerate(s.videos):
            name = v.name if len(v.name) <= 34 else v.name[:15] + "…" + v.name[-16:]
            self.video_combo.addItem(f"{self.ctrl.angle_label(i)}  ·  {name}")
            self.video_combo.setItemData(i, v.path, Qt.ToolTipRole)
        sc = s.scale
        vi = sc.video_index if sc.video_index is not None and sc.video_index < len(s.videos) else s.reference_video_index()
        self.video_combo.setCurrentIndex(vi or 0)
        self.video_combo.blockSignals(False)
        self._load(vi or 0, sc.frame)
        self.canvas.p1 = QPointF(*sc.p1) if sc.p1 else None
        self.canvas.p2 = QPointF(*sc.p2) if sc.p2 else None
        self.dist.blockSignals(True)
        self.dist.setValue(0 if sc.mm is None else (sc.mm / 10 if self.unit.currentText() == "cm" else sc.mm))
        self.dist.blockSignals(False)
        self.refresh("enter")

    def _load(self, i: int, frame: int | None = None) -> None:
        if not self.s.videos:
            return
        self._vid = i
        v = self.s.videos[i]
        src = self.ctrl.source(i)
        if src is None:
            return
        f = frame if frame is not None and 0 <= frame < src.frame_count else (v.start or 0)
        self._frame = f
        self.canvas.caption = f"{self.ctrl.angle_label(i)}  ·  {v.name}  ·  frame {f}"
        img = self.ctrl.frames.peek(v.path, f)
        if img is not None:
            self.canvas.set_image(img)
        else:
            self.canvas.set_image(self.ctrl.thumbs(i)[f], QSize(src.width, src.height))
            self._want = (v.path, f)
            self.ctrl.frames.request("scale", v.path, f)

    def _on_frame(self, ch: str, path: str, frame: int, img: QImage) -> None:
        if ch == "scale" and self._want == (path, frame):
            self.canvas.set_image(img)

    def _video_changed(self, i: int) -> None:
        self._load(i)
        self._store()

    def _points_changed(self) -> None:
        self._store()

    def _dist_changed(self, v: float) -> None:
        self._store()

    def _unit_changed(self, u: str) -> None:
        QSettings().setValue("scale_unit", u)
        self._store()

    def _clear(self) -> None:
        self.canvas.p1 = self.canvas.p2 = None
        self.canvas.update()
        self._store()

    def set_points(self, p1, p2, distance: float, unit: str = "cm") -> None:
        """Programmatic entry (scripts/tests)."""
        self.canvas.p1, self.canvas.p2 = QPointF(*p1), QPointF(*p2)
        self.unit.setCurrentText(unit)
        self.dist.setValue(distance)
        self._store()

    def _store(self) -> None:
        sc = self.s.scale
        c = self.canvas
        sc.p1 = (round(c.p1.x(), 2), round(c.p1.y(), 2)) if c.p1 else None
        sc.p2 = (round(c.p2.x(), 2), round(c.p2.y(), 2)) if c.p2 else None
        v = self.dist.value()
        sc.mm = None if v <= 0 else (v * 10 if self.unit.currentText() == "cm" else v)
        sc.video_index, sc.frame = self._vid, getattr(self, "_frame", None)
        self.ctrl.commit("scale")
        self.refresh("scale")

    def refresh(self, tag: str) -> None:
        sc = self.s.scale
        c = self.canvas
        c.update()
        if c.p1 is None:
            self.pts_lbl.setText("Click the first point on the scale bar.")
        elif c.p2 is None:
            self.pts_lbl.setText(f"Point 1 ({c.p1.x():.1f}, {c.p1.y():.1f}). Click the second point.")
        else:
            self.pts_lbl.setText(f"Point 1 ({c.p1.x():.1f}, {c.p1.y():.1f}) → point 2 ({c.p2.x():.1f}, {c.p2.y():.1f})")
        self.px_lbl.setText(f"Length {sc.px_distance:.1f} px" if sc.px_distance else "Length —")
        lo, hi = PLAUSIBLE_MM_PER_PX
        self.plaus_lbl.setText("" if not sc.mm_per_px or lo <= sc.mm_per_px <= hi else
                               f"Unusual scale ({sc.mm_per_px:.4f} mm/px; typical {lo}–{hi}). "
                               "Check the units (cm vs mm) and the points.")
        self.plaus_lbl.setVisible(bool(self.plaus_lbl.text()))
        if sc.mm_per_px:
            self.res_lbl.setText(f"{sc.mm_per_px:.4f} mm/px")
            self.res_sub.setText(f"{1 / sc.mm_per_px:.2f} px/mm · {sc.mm:g} mm over {sc.px_distance:.1f} px")
        else:
            self.res_lbl.setText("— mm/px")
            self.res_sub.setText("Needs two points and a distance. " + (
                "Required: the surface and the volume are in mm." if self.s.workflow == "surface" else
                "Optional: without it, results are in px only."))
        self.clear_btn.setEnabled(c.p1 is not None)
