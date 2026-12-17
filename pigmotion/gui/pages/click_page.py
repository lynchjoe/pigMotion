"""Stage 4: click the feature's centre of mass on every required slice frame, with live fusion."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QProgressBar, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ...fusion import fuse_session
from ...session import HIDDEN, Stage
from .. import theme, widgets
from ..controller import snapshot
from ..icons import ThemedIcons
from ..imageview import ImageView, marker, outlined_text, pill, pill_rect
from ..jobs import Runner
from ..plots import PathPlot, TracePlot
from ..timeline import FrameTrack
from ..widgets import ElidedLabel, NoWheelSpinBox, button, card, label, scroll_column
from .base import Page

HIT_PX = 14
HIDE_TIP = "The feature is not visible on this frame (X); the next frame follows like after a click"
HIDE_TIP_K0 = "Frame 0 is always visible: the feature lies on the probe axis at the first inhalation frame"
HIDDEN_BADGE = "⊘ Not visible in this frame"
UNDO_INVALIDATING = ("start", "end", "length", "videos", "info")   # change which frame a (video, k) means


class ClickCanvas(ImageView):
    """Crosshair cursor. A quick left click places; pressing on the current point drags it;
    pressing elsewhere and holding past HOLD_MS starts hold-to-track (holdStarted/holdEnded/holdCancelled)."""
    placed = Signal(QPointF)
    moved = Signal(QPointF)
    holdStarted = Signal(QPointF)
    holdEnded = Signal()
    holdCancelled = Signal()
    HOLD_MS = 250

    def __init__(self, parent=None):
        super().__init__(parent)
        self.point: QPointF | None = None
        self.ghost: QPointF | None = None
        self.hidden = False                 # frame marked "not visible": badge instead of a point
        self.tracking = ""                  # caption-strip badge text while a hold-run is active
        self._drag = False
        self._press: QPointF | None = None  # pending quick click (until release or hold timeout)
        self._holding = False
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(self.HOLD_MS)
        self._hold_timer.timeout.connect(self._hold_timeout)
        self.setCursor(Qt.CrossCursor)

    def default_cursor(self):
        return Qt.CrossCursor

    @property
    def holding(self) -> bool:
        return self._holding

    def _near_point(self, p: QPointF) -> bool:
        if self.point is None:
            return False
        a, b = self.to_widget(p), self.to_widget(self.point)
        return math.hypot(a.x() - b.x(), a.y() - b.y()) <= HIT_PX

    def cursor_image_pos(self) -> QPointF | None:
        """Cursor in image coords, or None when it is outside the image (or over the caption strip)."""
        m = self.mouse_img
        return m if m is not None and self.in_image(m) else None

    def on_press(self, p, e) -> None:
        if e.button() != Qt.LeftButton or self._pix is None:   # B11: never record without a picture
            return
        if self._near_point(p):
            self._drag = True
            self.setCursor(Qt.ClosedHandCursor)
        elif self.in_image(p):
            self._press = QPointF(p)
            self.mouse_img = QPointF(p)
            self._hold_timer.start()

    def _hold_timeout(self) -> None:
        if self._press is not None:
            p, self._press = self._press, None
            self._holding = True
            self.holdStarted.emit(p)

    def on_move(self, p, e) -> None:
        if self._drag:
            self.point = self.clamp_point(p)
        elif not self._space and not self._holding:
            self.setCursor(Qt.OpenHandCursor if self._near_point(p) else Qt.CrossCursor)
        self.update()

    def on_release(self, p, e) -> None:
        if e.button() != Qt.LeftButton:
            return
        if self._drag:
            self._drag = False
            self.setCursor(Qt.CrossCursor)
            self.moved.emit(self.point)
        elif self._press is not None:          # released before HOLD_MS: an ordinary click
            self._hold_timer.stop()
            p0, self._press = self._press, None
            self.placed.emit(p0)
        elif self._holding:
            self._holding = False
            self.holdEnded.emit()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape and (self._holding or self._press is not None):
            self._hold_timer.stop()
            self._press = None
            if self._holding:
                self._holding = False
                self.holdCancelled.emit()
            return
        super().keyPressEvent(e)

    def strip_reserve(self) -> float:
        return QFontMetricsF(theme.ui_font(12, bold=True)).horizontalAdvance(self.tracking) + 40 if self.tracking else 0.0

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if self.tracking:                       # "● tracking N fps" badge in the caption strip
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            f = theme.ui_font(12, bold=True)
            tw = QFontMetricsF(f).horizontalAdvance(self.tracking)
            r = QRectF(self._tools.x() - tw - 34, (self.STRIP - 22) / 2, tw + 24, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(200, 30, 30, 230))
            p.drawRoundedRect(r, 11, 11)
            p.setPen(QColor("white"))
            p.setFont(f)
            p.drawText(r, Qt.AlignCenter, self.tracking)
            p.end()

    def paint_overlay(self, p: QPainter) -> None:
        if self.hidden:                     # top-left of the image area; ultrasound is dark in both themes
            f = theme.ui_font(12, bold=True)
            v = self.view_rect()
            pill(p, pill_rect(f, HIDDEN_BADGE, v.left() + 12, v.top() + 10, h=24), HIDDEN_BADGE, f,
                 fg=QColor(theme.OVERLAY["hidden"]), bg=QColor(20, 18, 34, 200))
        if self.ghost is not None:
            marker(p, self.to_widget(self.ghost), 6, QColor(theme.OVERLAY["mark_alt"]), alpha=150, dashed=True)
        if self.point is not None:
            marker(p, self.to_widget(self.point), 8)
        m = self.mouse_img
        if m is not None and self.in_image(m) and not self._drag and self._pan_from is None:
            w = self.to_widget(m)
            v = self.view_rect()
            # long crosshair with a gap at the centre, outlined for black and bright backgrounds
            p.save()
            for pen in (QPen(QColor(0, 0, 0, 150), 3), QPen(QColor(255, 255, 255, 190), 1)):
                p.setPen(pen)
                for a, b in (((0, w.y()), (w.x() - 10, w.y())), ((w.x() + 10, w.y()), (self.width(), w.y())),
                             ((w.x(), v.top()), (w.x(), w.y() - 10)), ((w.x(), w.y() + 10), (w.x(), self.height()))):
                    p.drawLine(QPointF(*a), QPointF(*b))
            p.restore()
            outlined_text(p, QPointF(w.x() + 12, w.y() + 22), f"{m.x():.0f}, {m.y():.0f}", theme.ui_font(11))


class ClickPage(Page):
    stage = Stage.CLICK
    instruction_text = ("Click the feature's centre of mass (the next frame follows), press X if it is not visible, "
                        "or press and hold to track it. Drag a point to adjust; ⌘/Ctrl+Z undoes.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.seq: list[tuple[int, int]] = []
        self.idx = 0
        self.undo_stack: list[tuple] = []   # (video, k, mark before, mark after) or ("hold", video, {k: mark}, k0)
        self.result = None
        self._icons = ThemedIcons()
        self._fuse_timer = QTimer(self)
        self._fuse_timer.setSingleShot(True)
        self._fuse_timer.setInterval(30)
        self._fuse_timer.timeout.connect(self._recompute)
        # live fusion runs on a worker (jobs.Runner); one solve at a time, see _recompute
        self._fuser = Runner(self, "fuse")
        self._fuser.finished.connect(self._on_fused)
        self._fusing = False
        self._fuse_again = False            # the session changed while a solve was running
        self._fuse_token = 0                # token of the solve whose result is still wanted (0: none)
        ctrl.frames.frameReady.connect(self._on_frame)
        # B1: an undo entry is (video, k); any change of start/length/video list remaps that -> drop history
        ctrl.changed.connect(self._on_changed_any)
        # bound methods (not lambdas): Qt drops the connection when this page is destroyed
        theme.manager().changed.connect(self._on_theme)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = ClickCanvas()
        self.canvas.placed.connect(self.place)
        self.canvas.moved.connect(self.drag_to)
        self.canvas.holdStarted.connect(self.hold_start)
        self.canvas.holdEnded.connect(self.hold_end)
        self.canvas.holdCancelled.connect(self.hold_cancel)
        root.addWidget(self.canvas, 1)
        # hold-to-track run state (see hold_start)
        self.run: dict | None = None
        self._shown_key: tuple[int, int] | None = None     # (video, k) whose picture is on the canvas
        self._dwell = QTimer(self)
        self._dwell.setSingleShot(True)
        self._dwell.timeout.connect(self._hold_tick)

        side = QVBoxLayout()
        side.setSpacing(8)
        c, lay = card(None, margins=12, spacing=5)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.angle_lbl = label("", "h1")
        top.addWidget(self.angle_lbl)
        self.name_lbl = ElidedLabel("", "muted")
        top.addWidget(self.name_lbl, 1, Qt.AlignBottom)
        self.vid_lbl = label("", "badge")
        top.addWidget(self.vid_lbl)
        lay.addLayout(top)
        pr = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        pr.addWidget(self.progress, 1)
        self.prog_lbl = label("", "small")
        pr.addWidget(self.prog_lbl)
        lay.addLayout(pr)
        self.track = FrameTrack()
        self.track.setToolTip("")
        self.track.frameClicked.connect(self.go_frame)
        lay.addWidget(self.track)
        self.pass_lbl = label("", "small", wrap=True)
        lay.addWidget(self.pass_lbl)
        og = QHBoxLayout()
        self.offgrid_lbl = label("", "small", wrap=True)
        og.addWidget(self.offgrid_lbl, 1)
        self.offgrid_btn = button("Delete off-grid…", flat=True,
                                  tip="Remove labels on frames the current stride and visibility changes don't require")
        self.offgrid_btn.clicked.connect(self.delete_offgrid)
        og.addWidget(self.offgrid_btn)
        lay.addLayout(og)
        nav = QHBoxLayout()
        nav.setSpacing(6)
        self.prev_btn = button("Prev", tip="Previous required frame (←)")
        self.next_btn = button("Next", tip="Next required frame (→)")
        self.skip_btn = button("Next unlabelled", tip="Jump to the next required frame without a label (N)")
        self.undo_btn = button("Undo", tip="Undo last click, not-visible mark or drag (⌘/Ctrl+Z)")
        self.del_btn = button("Delete", tip="Remove the point or not-visible mark on this frame (Delete)")
        self.hide_btn = button("Not visible", tip=HIDE_TIP)
        for b, ic in ((self.prev_btn, "prev"), (self.next_btn, "next"), (self.skip_btn, "skip"),
                      (self.undo_btn, "undo"), (self.del_btn, "remove")):
            b.setFocusPolicy(Qt.NoFocus)
            b.setIconSize(QSize(14, 14))
            self._icons.bind(b, ic)
        self.hide_btn.setFocusPolicy(Qt.NoFocus)
        self.hide_btn.clicked.connect(self.hide_current)
        self.prev_btn.clicked.connect(lambda: self.go(self.idx - 1))
        self.next_btn.clicked.connect(lambda: self.go(self.idx + 1))
        self.skip_btn.clicked.connect(self.next_unclicked)
        self.undo_btn.clicked.connect(self.undo)
        self.del_btn.clicked.connect(self.delete_point)
        for b in (self.prev_btn, self.next_btn, self.skip_btn):
            nav.addWidget(b)
        lay.addLayout(nav)
        nav2 = QHBoxLayout()
        nav2.setSpacing(6)
        nav2.addWidget(self.hide_btn)
        nav2.addWidget(self.undo_btn)
        nav2.addWidget(self.del_btn)
        nav2.addStretch(1)
        lay.addLayout(nav2)
        nav3 = QHBoxLayout()
        nav3.setSpacing(6)
        nav2 = nav3
        nav2.addWidget(label("Click every"))
        self.stride = NoWheelSpinBox()
        self.stride.setRange(1, 100)
        self.stride.setFixedWidth(60)
        self.stride.setToolTip("Click every N frames; frames in between are interpolated")
        self.stride.valueChanged.connect(self._stride_changed)
        self.stride.editingFinished.connect(lambda: self.canvas.setFocus())   # B12: give arrows back
        nav2.addWidget(self.stride)
        nav2.addWidget(label("frames"))
        nav2.addStretch(1)
        nav2.addWidget(label("Hold-track at"))
        self.rate = NoWheelSpinBox()
        self.rate.setRange(1, 30)
        self.rate.setSuffix(" fps")
        self.rate.setFixedWidth(72)
        self.rate.setValue(int(QSettings().value("hold_rate", 5)))
        self.rate.setToolTip("Hold-to-track: press and hold on the feature and follow it with the cursor; required "
                             "frames of this video advance at this rate and each records where the cursor is at the "
                             "end of its display time. Release to stop, Esc to cancel, ⌘/Ctrl+Z undoes the whole hold.")
        self.rate.valueChanged.connect(lambda v: QSettings().setValue("hold_rate", int(v)))
        self.rate.editingFinished.connect(lambda: self.canvas.setFocus())
        nav2.addWidget(self.rate)
        lay.addLayout(nav2)
        side.addWidget(c)

        pc, pl = card(None, margins=10, spacing=4)
        hdr = QHBoxLayout()
        hdr.addWidget(label("Fused displacement (live)", "h2"))
        hdr.addStretch(1)
        self.views_lbl = label("", "small")
        hdr.addWidget(self.views_lbl)
        pl.addLayout(hdr)
        self.trace = TracePlot()
        self.trace.setMinimumHeight(100)
        pl.addWidget(self.trace, 3)
        prow = QHBoxLayout()
        prow.setSpacing(8)
        self.xy = PathPlot("x", "y")
        self.xz = PathPlot("x", "z", b_down=True)
        for w in (self.xy, self.xz):
            w.setMinimumHeight(96)
            prow.addWidget(w)
        pl.addLayout(prow, 3)
        side.addWidget(pc, 1)

        vc, vl = card(None, margins=10, spacing=4)
        vt = label("Videos · pick-noise RMS (px)", "h2")
        vt.setToolTip("RMS of the live fit's data-term residuals over the frames this video sees the feature: "
                      "lateral a·p − u, depth z − w.")
        vl.addWidget(vt)
        # one column per video; scrolls horizontally when many (C2)
        self.table = QTableWidget(3, 0)
        self.table.setVerticalHeaderLabels(["Done", "Lateral", "Depth"])
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectColumns)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table.setShowGrid(False)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setFixedHeight(3 * 20 + 26 + 14)
        self.table.horizontalHeader().setMinimumSectionSize(40)
        self.table.setFont(theme.ui_font(12))
        self.table.cellClicked.connect(lambda r, c: self.jump_video(c))
        self.table.horizontalHeader().sectionClicked.connect(self.jump_video)
        vl.addWidget(self.table)
        side.addWidget(vc)
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        self.side = scroll_column(sw, 404)
        root.addWidget(self.side)

    def _on_changed_any(self, tag: str) -> None:
        if tag in UNDO_INVALIDATING:     # B1: an undo entry is (video, k); these remap it -> drop history
            self.undo_stack.clear()
        if tag == "videos":              # indices re-sorted
            self.idx = 0

    def _on_theme(self) -> None:
        if self.isVisible():
            self._update_table()

    # -- sequence ---------------------------------------------------------
    # seq = every (video, k) in each video's required set (Session.required_indices(i)). That set grows
    # and shrinks as labels change (visibility transitions), so it is rebuilt after every edit (_reseq).
    def _build_seq(self) -> None:
        self.seq = [(i, k) for i in range(len(self.s.videos)) for k in self.s.required_indices(i)]

    def _reseq(self, key: tuple[int, int] | None = None) -> None:
        """Rebuild seq keeping idx on key (default: the current item); if key left the required set,
        on the next required frame of that video after it (else its last)."""
        if key is None and 0 <= self.idx < len(self.seq):
            key = self.seq[self.idx]
        self._build_seq()
        if key is None or not self.seq:
            self.idx = min(self.idx, max(len(self.seq) - 1, 0))
            return
        if key in self.seq:
            self.idx = self.seq.index(key)
            return
        i, k = key
        js = [j for j, (vi, kk) in enumerate(self.seq) if vi == i]
        later = [j for j in js if self.seq[j][1] > k]
        self.idx = (later or js[-1:] or [min(self.idx, len(self.seq) - 1)])[0]

    def on_reset(self) -> None:
        if self.run is not None:
            self._hold_finish()
        self.undo_stack.clear()
        self.idx = 0
        self.result = None                  # another session's fit; a solve still running is dropped too
        self._fuse_token = 0

    def shutdown(self) -> None:
        self._fuse_timer.stop()
        self._fuser.shutdown()

    def fusion_idle(self) -> bool:
        """No live fusion pending or running: the plots and RMS table show the current labels."""
        return not self._fusing and not self._fuse_timer.isActive()

    def leave(self) -> None:
        if self.run is not None:     # leaving the page ends a run like a release (saved, undoable)
            self.canvas._holding = False
            self.hold_end()

    def enter(self) -> None:
        self._build_seq()
        cur = None
        if self.seq and 0 <= self.idx < len(self.seq):
            cur = self.seq[self.idx]
        if cur is None:
            self.idx = 0
        if self.seq and self.s.is_frame_done(*self.seq[self.idx]):
            self.idx = self._next_missing_idx(self.idx)
        self.stride.blockSignals(True)
        self.stride.setValue(self.s.stride)
        self.stride.blockSignals(False)
        self.show_current()
        self._recompute()
        self.canvas.setFocus()

    def refresh(self, tag: str) -> None:
        if tag in ("start", "end", "length", "videos", "info", "angles", "stride", "theme"):
            cur = self.seq[self.idx] if 0 <= self.idx < len(self.seq) else None
            if self.run is None:
                self._reseq(cur)
            self.show_current()
        self._fuse_timer.start()

    def _next_missing_idx(self, j: int) -> int:
        """Seq index of the next unfinished frame after seq[j]: its own video first (wrapping), then the
        other videos (Session.next_missing_pick). j itself when nothing is missing."""
        if not self.seq:
            return 0
        nxt = self.s.next_missing_pick(*self.seq[j])
        return self.seq.index(nxt) if nxt in self.seq else j

    def go(self, j: int) -> None:
        if not self.seq:
            return
        self.idx = min(max(j, 0), len(self.seq) - 1)
        self.show_current()

    def go_frame(self, k: int) -> None:
        """Track click: frame k of the current video if it is required, else the nearest required one."""
        if not self.seq or self.run is not None:
            return
        i = self.seq[self.idx][0]
        js = [j for j, (vi, _) in enumerate(self.seq) if vi == i]
        self.go(min(js, key=lambda j: (abs(self.seq[j][1] - k), self.seq[j][1])))

    def _video_bounds(self) -> tuple[int, int]:
        """First and last sequence index of the current video."""
        i = self.seq[self.idx][0]
        js = [j for j, (vi, _) in enumerate(self.seq) if vi == i]
        return js[0], js[-1]

    def next_unclicked(self) -> None:
        self.go(self._next_missing_idx(self.idx))

    def _advance_after_pick(self, was_complete: bool, key: tuple[int, int]) -> None:
        """After a label on key = (i, k): next unfinished frame of video i after k (wrapping, so the frames
        around visibility changes come after the grid); once it is finished, the next video with missing
        frames. A re-pick in an already finished video steps on within that video."""
        i, k = key
        if was_complete:
            nxt = [kk for kk in self.s.required_indices(i) if kk > k]
            if nxt:
                self.idx = self.seq.index((i, nxt[0]))
        else:
            nxt = self.s.next_missing_pick(i, k)
            if nxt in self.seq:
                self.idx = self.seq.index(nxt)

    def jump_video(self, i: int) -> None:
        js = [j for j, (vi, k) in enumerate(self.seq) if vi == i]
        if not js:
            return
        miss = [j for j in js if not self.s.is_frame_done(i, self.seq[j][1])]
        self.go((miss or js)[0])

    # -- labels -----------------------------------------------------------
    def _set(self, i: int, k: int, m) -> None:
        """m: (x, y), HIDDEN or None (Session.set_mark)."""
        self.s.set_mark(i, k, m)

    def _can_click(self) -> bool:
        return bool(self.seq) and self.ctrl.source(self.seq[self.idx][0]) is not None and self.canvas._pix is not None

    def _label(self, m) -> None:
        """Put label m on the current frame, record undo, then advance like a click."""
        i, k = self.seq[self.idx]
        before = self.s.get_mark(i, k)
        was_complete = self.s.is_video_complete(i)
        self._set(i, k, m)
        self.undo_stack.append((i, k, before, m))
        self._reseq((i, k))
        self.ctrl.commit("clicks")
        done, total = self.s.click_progress()
        if done == total and not was_complete:
            self.ctrl.message.emit("All required frames labelled. Continue to Orientation →")
        else:
            self._advance_after_pick(was_complete, (i, k))
        self.show_current()

    def place(self, p: QPointF) -> None:
        if not self._can_click():
            return
        self._label((round(p.x(), 2), round(p.y(), 2)))

    def hide_current(self) -> None:
        """Mark the current frame "not visible" (X) and advance like a click."""
        if not self.seq or self.run is not None:
            return
        i, k = self.seq[self.idx]
        if k == 0:
            self.ctrl.message.emit("Frame 0 is always visible: the feature lies on the probe axis there")
            return
        if self.s.get_mark(i, k) == HIDDEN:
            return
        self._label(HIDDEN)

    def drag_to(self, p: QPointF) -> None:
        if not self._can_click():
            return
        i, k = self.seq[self.idx]
        before = self.s.get_mark(i, k)
        after = (round(p.x(), 2), round(p.y(), 2))
        if before == after:
            return
        self._set(i, k, after)
        self.undo_stack.append((i, k, before, after))
        self._reseq((i, k))
        self.ctrl.commit("clicks")
        self.show_current()

    def delete_point(self) -> None:
        if not self.seq:
            return
        i, k = self.seq[self.idx]
        before = self.s.get_mark(i, k)
        if before is None:
            return
        self._set(i, k, None)
        self.undo_stack.append((i, k, before, None))
        self._reseq((i, k))
        self.ctrl.commit("clicks")
        self.show_current()

    def undo(self) -> None:
        if self.run is not None:
            return
        while self.undo_stack:
            e = self.undo_stack.pop()
            if e[0] == "hold":                      # one step for a whole hold-run
                _, i, before, k0 = e
                for k, m in before.items():
                    self._set(i, k, m)
                self._reseq((i, k0))
                self.ctrl.commit("clicks")
                self.show_current()
                return
            i, k, before, after = e
            if i >= len(self.s.videos) or not k < (self.s.data_length(i) or 0):
                continue
            self._set(i, k, before)
            self._reseq((i, k))
            self.ctrl.commit("clicks")
            self.show_current()
            return
        self.ctrl.message.emit("Nothing to undo")

    def offgrid(self) -> dict[int, list[int]]:
        """Labels on frames the video's required set does not include (still used as knots)."""
        out = {}
        for i in range(len(self.s.videos)):
            req = set(self.s.required_indices(i))
            ks = sorted(k for k in self.s.marks(i) if k not in req)
            if ks:
                out[i] = ks
        return out

    def delete_offgrid(self) -> None:
        og = self.offgrid()
        n = sum(len(ks) for ks in og.values())
        if not n or not widgets.confirm(
                self, "Delete off-grid labels?",
                f"{n} label{'s' if n != 1 else ''} (clicks or not-visible marks) are on frames the every-"
                f"{self.s.stride}-frames grid doesn't require, but still shape the trajectory. Delete them?",
                f"Delete {n} labels", "Keep them"):
            return
        for i, ks in og.items():
            for k in ks:
                self._set(i, k, None)
        self.undo_stack.clear()
        self._reseq()
        self.ctrl.commit("clicks")
        self.show_current()

    def _stride_changed(self, v: int) -> None:
        self.s.set_stride(v)
        self.ctrl.commit("stride")

    # -- hold-to-track ----------------------------------------------------------------------------
    # Sampling rule: frame k is displayed for 1/rate s; the cursor position is sampled at the END of that
    # dwell (just before advancing), so the user has the whole dwell to settle on the feature. The press
    # position itself is the pick for the frame on screen when the hold began. A run records clicks only
    # (overwriting clicks and hidden marks alike) and walks the video's required frames, which it
    # re-reads after every record because clicks can open or close visibility transitions.
    def hold_start(self, p: QPointF) -> None:
        if not self._can_click() or self.run is not None:
            return
        i, k = self.seq[self.idx]
        rate = self.rate.value()
        self.run = {"video": i, "start": k, "before": {}, "rate": rate, "done": False,
                    "last_save": time.monotonic()}
        self.canvas.tracking = f"● tracking {rate} fps"
        self._hold_record(p)
        self._hold_advance()

    def _hold_record(self, p: QPointF) -> None:
        i, k = self.seq[self.idx]
        r = self.run
        if k not in r["before"]:
            r["before"][k] = self.s.get_mark(i, k)
        self.s.set_click(i, k, round(p.x(), 2), round(p.y(), 2))   # overwrites a click or hidden mark
        self._fuse_timer.start()                                    # debounced live fusion

    def _hold_advance(self) -> None:
        r = self.run
        i, k = self.seq[self.idx]
        self._reseq((i, k))
        nxt = [kk for kk in self.s.required_indices(i) if kk > k]
        if nxt:
            self.idx = self.seq.index((i, nxt[0]))
            self.show_current()
            self._dwell.start(int(1000 / r["rate"]))
        else:                                       # never roll into the next video
            r["done"] = True
            if (i, k) in self.seq:
                self.idx = self.seq.index((i, k))
            self.show_current()
            self.ctrl.message.emit("Hold reached the last frame of this video; release the mouse")
        self._maybe_save()

    def _hold_tick(self) -> None:
        r = self.run
        if r is None or r["done"]:
            return
        p = self.canvas.cursor_image_pos()
        if self._shown_key != self.seq[self.idx] or p is None:
            self._dwell.start(15)                   # not displayed yet, or cursor off the image: wait
            return
        self._hold_record(p)
        self._hold_advance()

    def _maybe_save(self) -> None:
        if time.monotonic() - self.run["last_save"] > 1.0:          # coalesce autosave during a run
            self.ctrl.save()
            self.run["last_save"] = time.monotonic()

    def _hold_finish(self) -> dict | None:
        self._dwell.stop()
        r, self.run = self.run, None
        self.canvas.tracking = ""
        self.canvas.update()
        return r

    def hold_end(self) -> None:
        r = self._hold_finish()
        if r is None:
            return
        changed = dict(r["before"])
        if changed:
            self.undo_stack.append(("hold", r["video"], changed, r["start"]))
        self._reseq()
        if r["done"]:       # reached the video's last frame: on release (not mid-gesture) move on like a click
            self.idx = self._next_missing_idx(self.idx)
        self.ctrl.commit("clicks")                  # always saved at release
        self.ctrl.message.emit(f"Tracked {len(changed)} frame{'s' if len(changed) != 1 else ''}")
        self.show_current()

    def hold_cancel(self) -> None:
        r = self._hold_finish()
        if r is None:
            return
        for k, b in r["before"].items():
            self._set(r["video"], k, b)
        self._reseq((r["video"], r["start"]))
        self.ctrl.commit("clicks")
        self.ctrl.message.emit("Hold cancelled; labels restored")
        self.show_current()

    def shortcut(self, name: str) -> bool:
        if self.run is not None:                    # no navigation while a hold-run owns the view
            return True

        def home():
            self.go(self._video_bounds()[0]) if self.seq else None

        def end():
            self.go(self._video_bounds()[1]) if self.seq else None
        acts = {"left": lambda: self.go(self.idx - 1), "right": lambda: self.go(self.idx + 1),
                "shift_left": lambda: self.go(self.idx - 10), "shift_right": lambda: self.go(self.idx + 10),
                "undo": self.undo, "next_unclicked": self.next_unclicked, "delete": self.delete_point,
                "hide": self.hide_current, "home": home, "end": end,
                "shift_home": lambda: self.go(0), "shift_end": lambda: self.go(len(self.seq) - 1)}
        if name in acts:
            acts[name]()
            return True
        return False

    # -- display ----------------------------------------------------------
    def pass_text(self, i: int) -> str:
        """Status line for video i's labelling pass (also used by tests)."""
        s = self.s
        second = s.second_pass(i)
        if second:
            return (f"Second pass: {len(second)} frame{'s' if len(second) != 1 else ''} around visibility changes "
                    "— label each as clicked or not visible.")
        miss = s.missing_clicks(i)
        if miss and len(miss) < len(s.required_indices(i)):
            return f"First pass: every {s.stride} frame{'s' if s.stride != 1 else ''} (X = not visible)."
        return ""

    def show_current(self) -> None:
        s = self.s
        L = s.common_length()
        if not self.seq or not L:
            self.canvas.placeholder = "Set start frames first"
            self.canvas.hidden = False
            self.canvas.set_image(None)
            self.track.set_data([], (), (), (), None)
            return
        i, k = self.seq[self.idx]
        v = s.videos[i]
        f = s.video_frame(i, k)
        src = self.ctrl.source(i)
        n = s.data_length(i)
        self.canvas.caption = (f"{self.ctrl.angle_label(i)}  ·  slice {k + 1}/{L}"
                               + (f" (file ends at {n})" if n < L else "") + f"  ·  frame {f}  ·  {v.name}")
        clicks = v.clicks
        self.canvas.point = QPointF(*clicks[k]) if k in clicks else None
        self.canvas.hidden = k in v.hidden
        prev = [kk for kk in clicks if kk < k]
        self.canvas.ghost = QPointF(*clicks[max(prev)]) if prev else None
        self._shown_key = None
        if src is not None:
            img = self.ctrl.frames.peek(v.path, f)
            if img is not None:
                self.canvas.set_image(img)
                self._shown_key = (i, k)
            else:
                th = self.ctrl.thumbs(i)
                if th:   # the thumbnail of this very slice counts as displayed
                    self.canvas.set_image(th[f], QSize(src.width, src.height))
                    self._shown_key = (i, k)
                self.ctrl.frames.request("click", v.path, f)
            ahead = [s.video_frame(vi, kk) for vi, kk in self.seq[self.idx + 1:self.idx + 4] if vi == i]
            self.ctrl.frames.prefetch(v.path, ahead)
        else:   # B11: never keep the previous video's picture under a new (video, k)
            self.canvas.placeholder = f"{v.name} is not loaded (missing or unreadable). Fix it on the Import page."
            self.canvas.point = self.canvas.ghost = None
            self.canvas.hidden = False
            self.canvas.set_image(None)
        self.canvas.update()
        req = s.required_indices(i)
        self.angle_lbl.setText(self.ctrl.angle_label(i))
        self.vid_lbl.setText(f"Video {i + 1} of {len(s.videos)}")
        self.name_lbl.set_text(v.name, v.path)
        done, total = s.click_progress()
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        vdone = sum(s.is_frame_done(i, kk) for kk in req)
        self.prog_lbl.setText(f"pick {req.index(k) + 1}/{len(req)} · {done}/{total} done")
        self.prog_lbl.setToolTip(f"Slice frame {k + 1} of {L}. This video: {vdone}/{len(req)} required frames "
                                 f"labelled ({len(v.hidden)} not visible). All videos: {done}/{total}.")
        self.track.set_data(s.resolved_states(i), clicks.keys(), v.hidden, s.missing_clicks(i), k)
        pt = self.pass_text(i)
        self.pass_lbl.setText(pt)
        self.pass_lbl.setProperty("role", "warn" if pt.startswith("Second") else "small")
        self.pass_lbl.style().unpolish(self.pass_lbl)
        self.pass_lbl.style().polish(self.pass_lbl)
        self.pass_lbl.setVisible(bool(pt))
        og = sum(len(ks) for ks in self.offgrid().values())
        self.offgrid_lbl.setText(f"{og} extra off-grid label{'s' if og != 1 else ''} (still used for the trajectory)"
                                 if og else "")
        self.offgrid_lbl.setVisible(bool(og))
        self.offgrid_btn.setVisible(bool(og))
        self.prev_btn.setEnabled(self.idx > 0)
        self.next_btn.setEnabled(self.idx < len(self.seq) - 1)
        self.del_btn.setEnabled(k in clicks or k in v.hidden)
        self.hide_btn.setEnabled(k != 0 and k not in v.hidden)
        self.hide_btn.setToolTip(HIDE_TIP_K0 if k == 0 else HIDE_TIP)
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.trace.cursor = k
        self.trace.update()
        self._update_table()

    def _on_frame(self, channel: str, path: str, frame: int, img: QImage) -> None:
        if channel != "click" or not self.seq or self.idx >= len(self.seq):
            return
        i, k = self.seq[self.idx]
        if i < len(self.s.videos) and path == self.s.videos[i].path and frame == self.s.video_frame(i, k):
            self.canvas.set_image(img)
            self._shown_key = (i, k)

    def table_values(self) -> list[tuple[str, str, str]]:
        """(done, lateral, depth) display strings per video (also used by tests)."""
        s = self.s
        r = self.result
        n = len(s.videos)
        ok = r is not None and len(r.used) == n
        out = []
        for i in range(n):
            req = s.required_indices(i)
            done = sum(s.is_frame_done(i, k) for k in req)
            rad = dep = "—"
            if ok and r.used[i]:
                if np.isfinite(r.lateral_rms_px[i]):
                    rad = f"{r.lateral_rms_px[i]:.2f}"
                if np.isfinite(r.depth_rms_px[i]):
                    dep = f"{r.depth_rms_px[i]:.2f}"
            out.append(("✓" if s.is_video_complete(i) else f"{done}", rad, dep))
        return out

    def _update_table(self) -> None:
        s = self.s
        n = len(s.videos)
        self.table.setColumnCount(n)
        self.table.setHorizontalHeaderLabels([self.ctrl.angle_label(i) for i in range(n)])
        hh = self.table.horizontalHeader()
        fits = n * 40 <= self.table.viewport().width() + 4
        hh.setSectionResizeMode(QHeaderView.Stretch if fits else QHeaderView.Fixed)
        if not fits:
            hh.setDefaultSectionSize(46)
        cur = self.seq[self.idx][0] if self.seq else -1
        for i, (c, rad, dep) in enumerate(self.table_values()):
            v = s.videos[i]
            req = s.required_indices(i)
            done = sum(s.is_frame_done(i, k) for k in req)
            tip = (f"{v.name}: {done}/{len(req)} required frames labelled ({len(v.clicks)} clicks, "
                   f"{len(v.hidden)} not visible)\nClick to jump to this video")
            for row, t in enumerate((c, rad, dep)):
                it = QTableWidgetItem(t)
                it.setTextAlignment(Qt.AlignCenter)
                it.setToolTip(tip)
                if row == 0 and t == "✓":
                    it.setForeground(theme.color("success"))   # rebuilt on theme change (C4)
                self.table.setItem(row, i, it)
        if 0 <= cur < n:
            self.table.selectColumn(cur)
            self.table.scrollToItem(self.table.item(0, cur))

    def _recompute(self) -> None:
        """Start the live fusion of the session as it is now, on the worker thread. While a solve runs,
        changes only mark it for one re-run when it finishes (the labels then, not one solve per change)."""
        s = self.s
        if not self.isVisible() or s.common_length() is None:
            return
        if self._fusing:
            self._fuse_again = True
            return
        snap = snapshot(s)                  # the GUI keeps editing the session while the worker reads
        self._fusing, self._fuse_again = True, False
        self._fuse_token = self._fuser.start(lambda job: fuse_session(snap, include_incomplete=True))

    def _on_fused(self, token: int, r, err: str) -> None:
        wanted = token == self._fuse_token  # else: of a session since replaced (on_reset)
        self._fusing = False
        again, self._fuse_again = self._fuse_again, False
        if again:
            self._recompute()
        # r is None: ValueError (nothing to fuse yet). A fit of another video list or length is being redone.
        if (r is not None and wanted and self.isVisible() and len(r.used) == len(self.s.videos)
                and r.length == self.s.common_length()):
            self._show_result(r)

    def _show_result(self, r) -> None:
        s = self.s
        self.result = r
        L = r.length
        k = np.arange(L)
        x, y, z = r.xyz_px.T
        used = [i for i in range(len(s.videos)) if r.used[i]]
        gaps = int(r.bridged.sum())
        msg = ""
        if not used:
            msg = "No data yet — click the first frames of a video."
        elif gaps:
            msg = f"{gaps} unseen frame{'s' if gaps != 1 else ''} so far: bridged (dashed)"
        cur = self.seq[self.idx][1] if self.seq else None
        self.trace.set_data(k, [("x", x, "x"), ("y", y, "y"), ("z (+deeper)", z, "z")], "px", cursor=cur, message=msg,
                            dashed=r.bridged)
        has = np.isfinite(x).any()
        self.xy.set_data(x, y, "px", cur, "" if has else "no data yet", dashed=r.bridged)
        self.xz.set_data(x, z, "px", cur, "" if has else "no data yet", dashed=r.bridged)
        self.views_lbl.setText(f"{len(used)} video{'s' if len(used) != 1 else ''}"
                               + (f" · {gaps} bridged" if gaps else ""))
        self._update_table()
