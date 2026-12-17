"""Surface stage 5: place the volume origin on the central depth axis. One (column, row) for every video:
the column is the image column of the probe's rotation axis, the row the depth of the origin."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QSlider, QVBoxLayout, QWidget

from ...session import Stage
from ...skin import profile_y
from .. import theme
from ..skinview import Beam, beam_of, draw_beam, draw_skin_line
from ..widgets import button, card, label, scroll_column
from .base import Page
from .scale_page import HIT_PX, ScaleCanvas


class OriginCanvas(ScaleCanvas):
    """ScaleCanvas' loupe with one point (p1 = the origin). Click places it; once set only a drag moves it
    (Shift keeps its column); a stray click never does."""
    originChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.beam: Beam | None = None       # drawn geometry (follows p1 while dragging)
        self.skin: list | None = None       # skin line of the shown frame
        self.skin_pinned = False
        self._col0 = 0.0

    def _near(self, p: QPointF) -> bool:
        if self.p1 is None:
            return False
        a, b = self.to_widget(p), self.to_widget(self.p1)
        return math.hypot(a.x() - b.x(), a.y() - b.y()) <= HIT_PX

    def on_press(self, p, e) -> None:
        if e.button() != Qt.LeftButton or not self.in_image(p) or self._pix is None:
            return
        if self.p1 is None:
            self.p1 = self.clamp_point(p)
            self._drag = "p1"
        elif self._near(p):
            self._drag = "p1"
        else:
            self.ignoredClick.emit()
            return
        self._col0 = self.p1.x()
        self.update()

    def on_move(self, p, e) -> None:
        if self._drag:
            q = self.clamp_point(p)
            self.p1 = QPointF(self._col0, q.y()) if e.modifiers() & Qt.ShiftModifier else q
        elif not self._space:
            self.setCursor(Qt.OpenHandCursor if self._near(p) else Qt.CrossCursor)
        self.update()

    def on_release(self, p, e) -> None:
        if self._drag:
            self._drag = None
            self.originChanged.emit()

    def paint_overlay(self, p: QPainter) -> None:
        if self.skin:
            draw_skin_line(p, self, self.skin, QColor(theme.OVERLAY["mark_alt" if self.skin_pinned else "mark"]))
        if self.p1 is not None:
            b = self.beam or Beam(origin=(0.0, 0.0))
            draw_beam(p, self, Beam((self.p1.x(), self.p1.y()), b.radius_px, b.alpha_deg), label=True)
        self._loupe(p)


class OriginPage(Page):
    stage = Stage.ORIGIN
    instruction_text = ("Click the volume origin on the probe's central depth axis; drag it or use the fields to "
                        "refine. One origin serves every video: switch video to check the axis sits right in each.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        ctrl.frames.frameReady.connect(self._on_frame)
        self.cur: int | None = None
        self.k = 0
        self._want: tuple[str, int] | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = OriginCanvas()
        self.canvas.originChanged.connect(self._dragged)
        self.canvas.ignoredClick.connect(lambda: self.ctrl.message.emit(
            "The origin is set: drag it, edit the fields, or Clear origin to place it again"))
        root.addWidget(self.canvas, 1)

        side = QVBoxLayout()
        side.setSpacing(10)
        c, lay = card("Shown frame")
        self.video_combo = QComboBox()
        self.video_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.video_combo.setMinimumContentsLength(12)
        self.video_combo.activated.connect(self.load)
        lay.addWidget(self.video_combo)
        row = QHBoxLayout()
        self.slice_lbl = label("Slice 1", "small")
        self.slice_lbl.setMinimumWidth(72)
        row.addWidget(self.slice_lbl)
        self.slice = QSlider(Qt.Horizontal)
        self.slice.setFocusPolicy(Qt.NoFocus)
        self.slice.setToolTip("Synced slice frame shown (with its skin line)")
        self.slice.valueChanged.connect(self._slice_moved)
        row.addWidget(self.slice, 1)
        lay.addLayout(row)
        lay.addWidget(label("The origin is the same pixel in every video. Its column is the rotation axis, so "
                            "the dashed line must run down the centre of the sector in each view.", "small",
                            wrap=True))
        side.addWidget(c)

        c, lay = card("Origin")
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        self.col = QDoubleSpinBox()
        self.row = QDoubleSpinBox()
        for r, (sp, text, tip) in enumerate(((self.col, "Column (axis)", "Image column of the rotation axis"),
                                             (self.row, "Depth row", "Image row of the origin on that axis"))):
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" px")
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.setMinimumWidth(110)
            sp.valueChanged.connect(self._field_changed)
            g.addWidget(label(text), r, 0)
            g.addWidget(sp, r, 1)
        g.setColumnStretch(0, 1)
        lay.addLayout(g)
        self.depth_lbl = label("", "h1")
        self.depth_lbl.setToolTip("Origin row minus the skin line's row on the axis, in mm (this frame)")
        lay.addWidget(self.depth_lbl)
        self.depth_sub = label("", "small", wrap=True)
        lay.addWidget(self.depth_sub)
        self.state_lbl = label("", wrap=True)
        lay.addWidget(self.state_lbl)
        brow = QHBoxLayout()
        self.clear_btn = button("Clear origin")
        self.clear_btn.clicked.connect(self.clear)
        self.fit_btn = button("Show array", tip="Zoom out until the array arc, 'depth toward the transducer' above "
                                                "the origin, is in view")
        self.fit_btn.clicked.connect(self.show_array)
        brow.addWidget(self.clear_btn)
        brow.addWidget(self.fit_btn)
        brow.addStretch(1)
        lay.addLayout(brow)
        side.addWidget(c)

        c, lay = card("Drawn on the image")
        self.legend_lbl = label("", "small", wrap=True)
        lay.addWidget(self.legend_lbl)
        side.addWidget(c)
        side.addStretch(1)
        side.addWidget(label("Shift keeps the column while dragging · scroll to zoom · right-drag or Space-drag to "
                             "pan · the loupe magnifies under the cursor", "small", wrap=True))
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 330))

    # -- state ----------------------------------------------------------------------------------
    def on_reset(self) -> None:
        self.cur, self.k = None, 0

    def enter(self) -> None:
        s = self.s
        if not s.videos:
            return
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        for i, v in enumerate(s.videos):
            name = v.name if len(v.name) <= 34 else v.name[:15] + "…" + v.name[-16:]
            self.video_combo.addItem(f"{self.ctrl.angle_label(i)}  ·  {name}")
            self.video_combo.setItemData(i, v.path, Qt.ToolTipRole)
        if self.cur is None or self.cur >= len(s.videos):
            self.cur = s.reference_video_index() or 0
        self.video_combo.setCurrentIndex(self.cur)
        self.video_combo.blockSignals(False)
        self.load(self.cur)

    def refresh(self, tag: str) -> None:
        if tag in ("videos", "info", "start", "end", "length") and self.s.videos:
            if tag == "videos":
                self.cur = None
            self.enter()
            return
        self._sync()

    def load(self, i: int) -> None:
        """Show video i at the current slice (the origin stays on the same pixel)."""
        s = self.s
        if not 0 <= i < len(s.videos):
            return
        self.cur = i
        if self.video_combo.currentIndex() != i:
            self.video_combo.setCurrentIndex(i)
        n = s.data_length(i) or 1
        self.k = min(self.k, n - 1)
        self.slice.blockSignals(True)
        self.slice.setRange(0, n - 1)
        self.slice.setValue(self.k)
        self.slice.setEnabled(n > 1)
        self.slice.blockSignals(False)
        self._show_frame()

    def set_slice(self, k: int) -> None:
        self.slice.setValue(int(k))

    def _slice_moved(self, k: int) -> None:
        self.k = int(k)
        self._show_frame()

    def _show_frame(self) -> None:
        s = self.s
        if self.cur is None or self.cur >= len(s.videos):
            return
        i = self.cur
        v = s.videos[i]
        src = self.ctrl.source(i)
        c = self.canvas
        if src is None:
            c.placeholder = f"{v.name} is not loaded"
            c.set_image(None)
            return
        f = min((v.start or 0) + self.k, src.frame_count - 1)
        c.caption = (f"{self.ctrl.angle_label(i)}  ·  " + (f"slice {self.k + 1}  ·  " if v.start is not None else "")
                     + f"frame {f}  ·  {v.name}")
        self.col.blockSignals(True)
        self.row.blockSignals(True)
        self.col.setRange(0.0, src.width - 0.1)
        self.row.setRange(0.0, src.height - 0.1)
        self.col.blockSignals(False)
        self.row.blockSignals(False)
        img = self.ctrl.frames.peek(v.path, f)
        if img is not None:
            c.set_image(img)
        else:
            c.set_image(self.ctrl.thumbs(i)[f], QSize(src.width, src.height))
            self._want = (v.path, f)
            self.ctrl.frames.request("origin", v.path, f)
        self._sync()

    def _on_frame(self, ch: str, path: str, frame: int, img: QImage) -> None:
        if ch == "origin" and self._want == (path, frame):
            self.canvas.set_image(img)

    # -- edits ----------------------------------------------------------------------------------
    def set_origin(self, x: float, y: float) -> None:
        """Programmatic entry (scripts/tests): same path as a click."""
        self._store((float(x), float(y)))

    def _dragged(self) -> None:
        p = self.canvas.p1
        self._store(None if p is None else (p.x(), p.y()))

    def _field_changed(self, _v: float) -> None:
        self._store((self.col.value(), self.row.value()))

    def clear(self) -> None:
        self._store(None)

    def _store(self, p: tuple[float, float] | None) -> None:
        new = None if p is None else (round(p[0], 1), round(p[1], 1))
        if new != self.s.origin:
            self.s.set_origin(new)
            self.ctrl.commit("origin")
        self._sync()

    def show_array(self) -> None:
        """Zoom out so the image and the array arc above it are both in view."""
        b = beam_of(self.s)
        c = self.canvas
        size = c.image_size()
        if b is None or b.top() is None or size.isEmpty():
            return
        rim = b.rim()
        x0 = min(0.0, rim[0].x() if rim else b.origin[0] - b.radius_px * 0.36)
        x1 = max(float(size.width()), rim[1].x() if rim else b.origin[0] + b.radius_px * 0.36)
        y0, y1 = min(0.0, b.top()) - 30, float(size.height())
        v = c.view_rect()
        c.set_view(min(v.width() / (x1 - x0), v.height() / (y1 - y0)), QPointF((x0 + x1) / 2, (y0 + y1) / 2))

    # -- display --------------------------------------------------------------------------------
    def skin_depth_mm(self) -> float | None:
        """Depth of the origin below the shown frame's skin line on the axis; None without a scale, an
        origin, or a line that reaches the axis."""
        s = self.s
        m = s.scale.mm_per_px
        if self.cur is None or s.origin is None or not m:
            return None
        pts = s.videos[self.cur].profiles.get(self.k)
        if not pts:
            return None
        y = float(profile_y(pts, [s.origin[0]])[0])
        return None if math.isnan(y) else (s.origin[1] - y) * m

    def _sync(self) -> None:
        s, c = self.s, self.canvas
        o = s.origin
        if not c._drag:
            c.p1 = QPointF(*o) if o else None
        c.beam = beam_of(s)
        if self.cur is not None and self.cur < len(s.videos):
            v = s.videos[self.cur]
            c.skin = v.profiles.get(self.k)
            c.skin_pinned = self.k in v.pinned
        c.update()
        for sp, val in ((self.col, o[0] if o else 0.0), (self.row, o[1] if o else 0.0)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.setEnabled(o is not None)
            sp.blockSignals(False)
        self.slice_lbl.setText(f"Slice {self.k + 1}")
        self.clear_btn.setEnabled(o is not None)
        m = s.scale.mm_per_px
        d = self.skin_depth_mm()
        b = c.beam
        self.fit_btn.setEnabled(b is not None and b.radius_px is not None)
        if o is None:
            self.depth_lbl.setText("— mm below skin")
            self.depth_sub.setText("")
            self.state_lbl.setProperty("role", "warn")
            self.state_lbl.setText("Not set yet: click the origin on the central depth axis.")
        else:
            self.state_lbl.setProperty("role", "ok")
            self.state_lbl.setText(f"Origin at column {o[0]:.1f}, row {o[1]:.1f} px in every video.")
            if d is not None:
                self.depth_lbl.setText(f"{d:.1f} mm below skin")
                self.depth_sub.setText("On the axis, in this frame." if d > 0 else
                                       "The origin is above the skin line on this frame: it should be in tissue.")
            else:
                self.depth_lbl.setText("— mm below skin")
                self.depth_sub.setText("Needs the scale (Scale step)." if not m else
                                       "No skin line reaches the axis on this frame (Segment step).")
        self.state_lbl.style().unpolish(self.state_lbl)
        self.state_lbl.style().polish(self.state_lbl)
        vol = s.volume
        parts = ["Dashed: the rotation axis through the origin column."]
        if b is not None and b.radius_px is not None:
            parts.append(f"Arc: the array, {vol.depth_mm:g} mm above the origin"
                         + (" (above the image: Show array)." if b.top() < 0 else "."))
            parts.append(f"Rays: the beam cone's rim for a {vol.aperture_mm:g} mm aperture." if b.alpha_deg is not None
                         else "Enter the aperture diameter on the Volume step to see the beam cone's rim rays.")
        elif o is not None:
            parts.append("Set the scale to see the array arc and the beam cone.")
        parts.append("Cyan / yellow: this frame's skin line (auto / hand-edited).")
        self.legend_lbl.setText(" ".join(parts))

    def shortcut(self, name: str) -> bool:
        step = {"left": -1, "right": 1, "shift_left": -10, "shift_right": 10, "home": -10**9, "end": 10**9}.get(name)
        if step is None or not self.slice.isEnabled():
            return False
        self.slice.setValue(min(max(self.k + step, 0), self.slice.maximum()))
        return True
