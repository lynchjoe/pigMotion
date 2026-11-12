"""Stage 7 (optional): click the feature's two lateral edges on slice 0 of every video -> feature width.

The fusion uses the width seen at theta_i + 90 deg (Session.half_extent_px) as how far out of video i's
plane the feature may sit while that video still sees it.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ...session import DEFAULT_FEATURE_WIDTH_MM, Stage
from .. import theme
from ..imageview import marker, outlined_text
from ..widgets import button, card, label, scroll_column
from .base import Page
from .scale_page import ScaleCanvas


class WidthCanvas(ScaleCanvas):
    """ScaleCanvas interaction (two draggable points, loupe, third click ignored); draws a horizontal
    bracket because only the image-x separation is the width."""
    mm_per_px: float | None = None

    def paint_overlay(self, p: QPainter) -> None:
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        mark = QColor(theme.OVERLAY["mark"])
        if self.p1 is not None and self.p2 is not None:
            a, b = self.to_widget(self.p1), self.to_widget(self.p2)
            yb = min(a.y(), b.y()) - 22                      # bracket above both points
            for pen in (QPen(QColor(0, 0, 0, 200), 4.5), QPen(mark, 1.8)):
                p.setPen(pen)
                p.drawLine(QPointF(a.x(), yb), QPointF(b.x(), yb))
                for q in (a, b):
                    p.drawLine(QPointF(q.x(), yb - 6), QPointF(q.x(), yb + 6))
            dash = QPen(mark, 1, Qt.DashLine)
            p.setPen(dash)
            for q in (a, b):
                p.drawLine(QPointF(q.x(), yb + 6), QPointF(q.x(), q.y() - 9))
            w = abs(self.p2.x() - self.p1.x())
            txt = f"{w:.1f} px" + (f"  ·  {w * self.mm_per_px:.2f} mm" if self.mm_per_px else "")
            f = theme.ui_font(13, bold=True)
            tw = QFontMetricsF(f).horizontalAdvance(txt)
            mx = (a.x() + b.x()) / 2 - tw / 2
            v = self.view_rect()
            outlined_text(p, QPointF(min(max(mx, 6), self.width() - tw - 6), max(yb - 10, v.top() + 18)), txt, f)
        for name, q in (("1", self.p1), ("2", self.p2)):
            if q is not None:
                w = self.to_widget(q)
                marker(p, w, 6)
                outlined_text(p, QPointF(w.x() - 22, w.y() + 22), name, theme.ui_font(12, bold=True))
        p.restore()
        self._loupe(p)


class WidthPage(Page):
    stage = Stage.WIDTH
    instruction_text = ("Optional: on each video's first slice, click the feature's left and right edges. The width "
                        "tells the fusion how far out of a probe plane the feature can still be seen.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        ctrl.frames.frameReady.connect(self._on_frame)
        self.cur: int | None = None
        self._want: tuple[str, int] | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = WidthCanvas()
        self.canvas.pointsChanged.connect(self._points_changed)
        self.canvas.ignoredClick.connect(lambda: self.ctrl.message.emit(
            "Both edges are set: drag a point to move it, or Clear to start over"))
        root.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        side.setSpacing(10)
        c, lay = card("Videos")
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Angle", "Width (px)", "Width (mm)"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setFont(theme.ui_font(12))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.cellClicked.connect(lambda r, _c: self.load(r))
        lay.addWidget(self.table, 1)
        self.count_lbl = label("", "small", wrap=True)
        lay.addWidget(self.count_lbl)
        side.addWidget(c, 1)
        c, lay = card("This video")
        self.cur_lbl = label("", "h1")
        self.pts_lbl = label("", "small", wrap=True)
        lay.addWidget(self.cur_lbl)
        lay.addWidget(self.pts_lbl)
        row = QHBoxLayout()
        self.clear_btn = button("Clear")
        self.clear_btn.clicked.connect(self._clear)
        self.next_btn = button("Next unmeasured")
        self.next_btn.clicked.connect(self.next_unmeasured)
        row.addWidget(self.clear_btn)
        row.addWidget(self.next_btn)
        row.addStretch(1)
        lay.addLayout(row)
        side.addWidget(c)
        side.addWidget(label(f"Only the left–right (image x) separation counts. Unmeasured: the others' widths are "
                             f"interpolated over angle; none measured: {DEFAULT_FEATURE_WIDTH_MM:g} mm. "
                             "Scroll to zoom · the loupe magnifies.", "small", wrap=True))
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 320))

    def on_reset(self) -> None:
        self.cur = None

    def enter(self) -> None:
        n = len(self.s.videos)
        if not n:
            return
        if self.cur is None or self.cur >= n:
            miss = [i for i in range(n) if self.s.videos[i].width is None]
            self.cur = (miss or [0])[0]
        self.load(self.cur)

    def refresh(self, tag: str) -> None:
        if tag in ("videos", "info", "start") and self.s.videos:
            self.enter()
            return
        self._update_side()

    def load(self, i: int) -> None:
        s = self.s
        if not 0 <= i < len(s.videos):
            return
        self.cur = i
        v = s.videos[i]
        w = v.width
        self.canvas.p1 = QPointF(*w[0]) if w else None
        self.canvas.p2 = QPointF(*w[1]) if w else None
        self.canvas.mm_per_px = s.scale.mm_per_px
        src = self.ctrl.source(i)
        if src is None or v.start is None:
            self.canvas.placeholder = f"{v.name}: " + ("not loaded" if src is None else "no start frame yet")
            self.canvas.set_image(None)
        else:
            f = v.start                                  # slice 0: the feature is on the probe axis there
            self.canvas.caption = f"{self.ctrl.angle_label(i)}  ·  slice 1 (frame {f})  ·  {v.name}"
            img = self.ctrl.frames.peek(v.path, f)
            if img is not None:
                self.canvas.set_image(img)
            else:
                self.canvas.set_image(self.ctrl.thumbs(i)[f], QSize(src.width, src.height))
                self._want = (v.path, f)
                self.ctrl.frames.request("width", v.path, f)
        self.canvas.update()
        self._update_side()

    def _on_frame(self, ch: str, path: str, frame: int, img: QImage) -> None:
        if ch == "width" and self._want == (path, frame):
            self.canvas.set_image(img)

    def set_points(self, p1, p2) -> None:
        """Programmatic entry (scripts/tests): same path as two clicks."""
        self.canvas.p1, self.canvas.p2 = QPointF(*p1), QPointF(*p2)
        self._points_changed()

    def _points_changed(self) -> None:
        c, i = self.canvas, self.cur
        if i is None:
            return
        was = self.s.videos[i].width is not None
        if c.p1 is not None and c.p2 is not None:
            self.s.set_width(i, (round(c.p1.x(), 2), round(c.p1.y(), 2)), (round(c.p2.x(), 2), round(c.p2.y(), 2)))
        else:
            self.s.set_width(i, None, None)
        self.ctrl.commit("width")
        if not was and self.s.videos[i].width is not None:
            self.ctrl.message.emit(f"{self.ctrl.angle_label(i)}: width {self.s.videos[i].width_px:.1f} px")
            self.next_unmeasured()
        else:
            self._update_side()

    def next_unmeasured(self) -> None:
        n = len(self.s.videos)
        for d in range(1, n + 1):
            j = (self.cur + d) % n
            if self.s.videos[j].width is None:
                self.load(j)
                return
        self._update_side()

    def _clear(self) -> None:
        self.canvas.p1 = self.canvas.p2 = None
        self.canvas.update()
        self._points_changed()

    def _update_side(self) -> None:
        s = self.s
        mmpp = s.scale.mm_per_px
        self.table.setRowCount(len(s.videos))
        for i, v in enumerate(s.videos):
            w = v.width_px
            for col, txt in enumerate((self.ctrl.angle_label(i), "—" if w is None else f"{w:.1f}",
                                       "—" if w is None or not mmpp else f"{w * mmpp:.2f}")):
                it = QTableWidgetItem(txt)
                it.setTextAlignment((Qt.AlignLeft if col == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                it.setToolTip(v.name)
                self.table.setItem(i, col, it)
        if self.cur is not None and self.cur < len(s.videos):
            self.table.selectRow(self.cur)
            v = s.videos[self.cur]
            self.cur_lbl.setText(self.ctrl.angle_label(self.cur))
            c = self.canvas
            if c.p1 is None:
                self.pts_lbl.setText("Click the feature's left edge.")
            elif c.p2 is None:
                self.pts_lbl.setText("Now its right edge.")
            else:
                self.pts_lbl.setText(f"Width {v.width_px:.1f} px" + (f" = {v.width_px * mmpp:.2f} mm" if mmpp else
                                                                    " (set a scale for mm)"))
            self.clear_btn.setEnabled(c.p1 is not None)
        m = len(s.measured_widths())
        self.count_lbl.setText(f"{m} of {len(s.videos)} measured")
        self.next_btn.setEnabled(m < len(s.videos))
