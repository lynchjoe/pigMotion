"""Stage 4: click the feature's centre of mass on every required slice frame, with live fusion."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QProgressBar, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ...fusion import fuse_session
from ...session import Stage
from .. import theme, widgets
from ..icons import ThemedIcons
from ..imageview import ImageView, marker, outlined_text
from ..plots import PathPlot, TracePlot
from ..widgets import ElidedLabel, NoWheelSpinBox, button, card, label, scroll_column
from .base import Page

HIT_PX = 14
UNDO_INVALIDATING = ("start", "end", "length", "videos", "info")   # change which frame a (video, k) means


class ClickCanvas(ImageView):
    """Crosshair cursor; left-click places, dragging the current point moves it."""
    placed = Signal(QPointF)
    moved = Signal(QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.point: QPointF | None = None
        self.ghost: QPointF | None = None
        self._drag = False
        self.setCursor(Qt.CrossCursor)

    def default_cursor(self):
        return Qt.CrossCursor

    def _near_point(self, p: QPointF) -> bool:
        if self.point is None:
            return False
        a, b = self.to_widget(p), self.to_widget(self.point)
        return math.hypot(a.x() - b.x(), a.y() - b.y()) <= HIT_PX

    def on_press(self, p, e) -> None:
        if e.button() != Qt.LeftButton or self._pix is None:   # B11: never record without a picture
            return
        if self._near_point(p):
            self._drag = True
            self.setCursor(Qt.ClosedHandCursor)
        elif self.in_image(p):
            self.placed.emit(p)

    def on_move(self, p, e) -> None:
        if self._drag:
            self.point = self.clamp_point(p)
        elif not self._space:
            self.setCursor(Qt.OpenHandCursor if self._near_point(p) else Qt.CrossCursor)
        self.update()

    def on_release(self, p, e) -> None:
        if self._drag:
            self._drag = False
            self.setCursor(Qt.CrossCursor)
            self.moved.emit(self.point)

    def paint_overlay(self, p: QPainter) -> None:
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
    instruction_text = ("Click the feature's centre of mass; the next required frame follows. "
                        "Drag a point to adjust; ⌘/Ctrl+Z undoes.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.seq: list[tuple[int, int]] = []
        self.idx = 0
        self.undo_stack: list[tuple[int, int, tuple | None, tuple | None]] = []
        self.result = None
        self._icons = ThemedIcons()
        self._fuse_timer = QTimer(self)
        self._fuse_timer.setSingleShot(True)
        self._fuse_timer.setInterval(30)
        self._fuse_timer.timeout.connect(self._recompute)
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
        root.addWidget(self.canvas, 1)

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
        og = QHBoxLayout()
        self.offgrid_lbl = label("", "small", wrap=True)
        og.addWidget(self.offgrid_lbl, 1)
        self.offgrid_btn = button("Delete off-grid…", flat=True,
                                  tip="Remove clicks that are not on the current stride grid")
        self.offgrid_btn.clicked.connect(self.delete_offgrid)
        og.addWidget(self.offgrid_btn)
        lay.addLayout(og)
        nav = QHBoxLayout()
        nav.setSpacing(6)
        self.prev_btn = button("Prev", tip="Previous required frame (←)")
        self.next_btn = button("Next", tip="Next required frame (→)")
        self.skip_btn = button("Next unclicked", tip="Jump to the next frame without a click (N)")
        self.undo_btn = button("Undo", tip="Undo last click or drag (⌘/Ctrl+Z)")
        self.del_btn = button("Delete", tip="Remove the point on this frame (Delete)")
        for b, ic in ((self.prev_btn, "prev"), (self.next_btn, "next"), (self.skip_btn, "skip"),
                      (self.undo_btn, "undo"), (self.del_btn, "remove")):
            b.setFocusPolicy(Qt.NoFocus)
            b.setIconSize(QSize(14, 14))
            self._icons.bind(b, ic)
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
        nav2.addWidget(self.undo_btn)
        nav2.addWidget(self.del_btn)
        nav2.addStretch(1)
        nav2.addWidget(label("Every"))
        self.stride = NoWheelSpinBox()
        self.stride.setRange(1, 100)
        self.stride.setFixedWidth(60)
        self.stride.setToolTip("Click every N frames; frames in between are interpolated")
        self.stride.valueChanged.connect(self._stride_changed)
        self.stride.editingFinished.connect(lambda: self.canvas.setFocus())   # B12: give arrows back
        nav2.addWidget(self.stride)
        nav2.addWidget(label("frames"))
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
        vt.setToolTip("Lateral needs ≥3 fused videos (0 by construction with 2); depth needs ≥2.")
        vl.addWidget(vt)
        # one column per video; scrolls horizontally when many (C2)
        self.table = QTableWidget(3, 0)
        self.table.setVerticalHeaderLabels(["Clicks", "Lateral", "Depth"])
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
    def _build_seq(self) -> None:
        req = self.s.required_indices()
        self.seq = [(i, k) for i in range(len(self.s.videos)) for k in req]

    def on_reset(self) -> None:
        self.undo_stack.clear()
        self.idx = 0

    def enter(self) -> None:
        self._build_seq()
        cur = None
        if self.seq and 0 <= self.idx < len(self.seq):
            cur = self.seq[self.idx]
        if cur is None or (cur[1] in self.s.videos[cur[0]].clicks):
            self.idx = self._first_missing(0)
        self.stride.blockSignals(True)
        self.stride.setValue(self.s.stride)
        self.stride.blockSignals(False)
        self.show_current()
        self._recompute()
        self.canvas.setFocus()

    def refresh(self, tag: str) -> None:
        if tag in ("start", "end", "length", "videos", "info", "angles", "stride", "theme"):
            cur = self.seq[self.idx] if 0 <= self.idx < len(self.seq) else None
            self._build_seq()
            self.idx = self.seq.index(cur) if cur in self.seq else min(self.idx, max(len(self.seq) - 1, 0))
            self.show_current()
        self._fuse_timer.start()

    def _first_missing(self, start: int) -> int:
        n = len(self.seq)
        for d in range(n):
            j = (start + d) % n
            i, k = self.seq[j]
            if k not in self.s.videos[i].clicks:
                return j
        return min(start, max(n - 1, 0))

    def go(self, j: int) -> None:
        if not self.seq:
            return
        self.idx = min(max(j, 0), len(self.seq) - 1)
        self.show_current()

    def _video_bounds(self) -> tuple[int, int]:
        """First and last sequence index of the current video."""
        i = self.seq[self.idx][0]
        js = [j for j, (vi, _) in enumerate(self.seq) if vi == i]
        return js[0], js[-1]

    def next_unclicked(self) -> None:
        self.go(self._first_missing(self.idx + 1))

    def jump_video(self, i: int) -> None:
        js = [j for j, (vi, k) in enumerate(self.seq) if vi == i]
        if not js:
            return
        miss = [j for j in js if self.seq[j][1] not in self.s.videos[i].clicks]
        self.go((miss or js)[0])

    # -- clicks -----------------------------------------------------------
    def _set(self, i: int, k: int, xy: tuple | None) -> None:
        if xy is None:
            self.s.remove_click(i, k)
        else:
            self.s.set_click(i, k, *xy)

    def _can_click(self) -> bool:
        return bool(self.seq) and self.ctrl.source(self.seq[self.idx][0]) is not None and self.canvas._pix is not None

    def place(self, p: QPointF) -> None:
        if not self._can_click():
            return
        i, k = self.seq[self.idx]
        before = self.s.videos[i].clicks.get(k)
        after = (round(p.x(), 2), round(p.y(), 2))
        self._set(i, k, after)
        self.undo_stack.append((i, k, before, after))
        self.ctrl.commit("clicks")
        done, total = self.s.click_progress()
        if done == total:
            self.ctrl.message.emit("All required frames clicked. Continue to Orientation →")
        elif self.idx < len(self.seq) - 1:
            self.idx += 1
        else:
            self.idx = self._first_missing(0)
        self.show_current()

    def drag_to(self, p: QPointF) -> None:
        if not self._can_click():
            return
        i, k = self.seq[self.idx]
        before = self.s.videos[i].clicks.get(k)
        after = (round(p.x(), 2), round(p.y(), 2))
        if before == after:
            return
        self._set(i, k, after)
        self.undo_stack.append((i, k, before, after))
        self.ctrl.commit("clicks")
        self.show_current()

    def delete_point(self) -> None:
        if not self.seq:
            return
        i, k = self.seq[self.idx]
        before = self.s.videos[i].clicks.get(k)
        if before is None:
            return
        self._set(i, k, None)
        self.undo_stack.append((i, k, before, None))
        self.ctrl.commit("clicks")
        self.show_current()

    def undo(self) -> None:
        while self.undo_stack:
            i, k, before, after = self.undo_stack.pop()
            if i >= len(self.s.videos) or (i, k) not in self.seq:
                continue
            self._set(i, k, before)
            self.ctrl.commit("clicks")
            self.go(self.seq.index((i, k)))
            return
        self.ctrl.message.emit("Nothing to undo")

    def offgrid(self) -> dict[int, list[int]]:
        req = set(self.s.required_indices())
        return {i: sorted(k for k in v.clicks if k not in req) for i, v in enumerate(self.s.videos)
                if any(k not in req for k in v.clicks)}

    def delete_offgrid(self) -> None:
        og = self.offgrid()
        n = sum(len(ks) for ks in og.values())
        if not n or not widgets.confirm(
                self, "Delete off-grid clicks?",
                f"{n} click{'s' if n != 1 else ''} are not on the every-{self.s.stride}-frames grid but still shape "
                "the interpolated trajectory. Delete them?", f"Delete {n} clicks", "Keep them"):
            return
        for i, ks in og.items():
            for k in ks:
                self.s.remove_click(i, k)
        self.undo_stack.clear()
        self.ctrl.commit("clicks")
        self.show_current()

    def _stride_changed(self, v: int) -> None:
        self.s.set_stride(v)
        self.ctrl.commit("stride")

    def shortcut(self, name: str) -> bool:
        def home():
            self.go(self._video_bounds()[0]) if self.seq else None

        def end():
            self.go(self._video_bounds()[1]) if self.seq else None
        acts = {"left": lambda: self.go(self.idx - 1), "right": lambda: self.go(self.idx + 1),
                "shift_left": lambda: self.go(self.idx - 10), "shift_right": lambda: self.go(self.idx + 10),
                "undo": self.undo, "next_unclicked": self.next_unclicked, "delete": self.delete_point,
                "home": home, "end": end,
                "shift_home": lambda: self.go(0), "shift_end": lambda: self.go(len(self.seq) - 1)}
        if name in acts:
            acts[name]()
            return True
        return False

    # -- display ----------------------------------------------------------
    def show_current(self) -> None:
        s = self.s
        L = s.common_length()
        if not self.seq or not L:
            self.canvas.placeholder = "Set start frames first"
            self.canvas.set_image(None)
            return
        i, k = self.seq[self.idx]
        v = s.videos[i]
        f = s.video_frame(i, k)
        src = self.ctrl.source(i)
        self.canvas.caption = f"{self.ctrl.angle_label(i)}  ·  slice {k + 1}/{L}  ·  frame {f}  ·  {v.name}"
        clicks = v.clicks
        self.canvas.point = QPointF(*clicks[k]) if k in clicks else None
        prev = [kk for kk in clicks if kk < k]
        self.canvas.ghost = QPointF(*clicks[max(prev)]) if prev else None
        if src is not None:
            img = self.ctrl.frames.peek(v.path, f)
            if img is not None:
                self.canvas.set_image(img)
            else:
                th = self.ctrl.thumbs(i)
                self.canvas.set_image(th[f], QSize(src.width, src.height))
                self.ctrl.frames.request("click", v.path, f)
            ahead = [s.video_frame(vi, kk) for vi, kk in self.seq[self.idx + 1:self.idx + 4] if vi == i]
            self.ctrl.frames.prefetch(v.path, ahead)
        else:   # B11: never keep the previous video's picture under a new (video, k)
            self.canvas.placeholder = f"{v.name} is not loaded (missing or unreadable). Fix it on the Import page."
            self.canvas.point = self.canvas.ghost = None
            self.canvas.set_image(None)
        self.canvas.update()
        req = s.required_indices()
        self.angle_lbl.setText(self.ctrl.angle_label(i))
        self.vid_lbl.setText(f"Video {i + 1} of {len(s.videos)}")
        self.name_lbl.set_text(v.name, v.path)
        done, total = s.click_progress()
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.prog_lbl.setText(f"pick {req.index(k) + 1}/{len(req)} · {done}/{total} clicks")
        self.prog_lbl.setToolTip(f"Slice frame {k + 1} of {L}; {len(req)} required frames per video")
        og = sum(len(ks) for ks in self.offgrid().values())
        self.offgrid_lbl.setText(f"{og} extra off-grid click{'s' if og != 1 else ''} (still used for interpolation)"
                                 if og else "")
        self.offgrid_lbl.setVisible(bool(og))
        self.offgrid_btn.setVisible(bool(og))
        self.prev_btn.setEnabled(self.idx > 0)
        self.next_btn.setEnabled(self.idx < len(self.seq) - 1)
        self.del_btn.setEnabled(k in clicks)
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

    def table_values(self) -> list[tuple[str, str, str]]:
        """(clicks, lateral, depth) display strings per video (also used by tests)."""
        s = self.s
        req = s.required_indices()
        r = self.result
        n = len(s.videos)
        nviews = int(r.used.sum()) if r is not None and len(r.used) == n else 0
        out = []
        for i, v in enumerate(s.videos):
            done = sum(k in v.clicks for k in req)
            lat = dep = "—"
            if nviews and r.used[i]:
                if nviews >= 3 and np.isfinite(r.lateral_rms_px[i]):
                    lat = f"{r.lateral_rms_px[i]:.2f}"
                if nviews >= 2 and np.isfinite(r.depth_rms_px[i]):   # C8: 1 view -> 0 by construction
                    dep = f"{r.depth_rms_px[i]:.2f}"
            out.append(("✓" if req and done == len(req) else f"{done}", lat, dep))
        return out

    def _update_table(self) -> None:
        s = self.s
        req = s.required_indices()
        n = len(s.videos)
        self.table.setColumnCount(n)
        self.table.setHorizontalHeaderLabels([self.ctrl.angle_label(i) for i in range(n)])
        hh = self.table.horizontalHeader()
        fits = n * 40 <= self.table.viewport().width() + 4
        hh.setSectionResizeMode(QHeaderView.Stretch if fits else QHeaderView.Fixed)
        if not fits:
            hh.setDefaultSectionSize(46)
        cur = self.seq[self.idx][0] if self.seq else -1
        for i, (c, lat, dep) in enumerate(self.table_values()):
            v = s.videos[i]
            done = sum(k in v.clicks for k in req)
            for row, t in enumerate((c, lat, dep)):
                it = QTableWidgetItem(t)
                it.setTextAlignment(Qt.AlignCenter)
                it.setToolTip(f"{v.name}: {done}/{len(req)} required frames clicked\nClick to jump to this video")
                if row == 0 and t == "✓":
                    it.setForeground(theme.color("success"))   # rebuilt on theme change (C4)
                self.table.setItem(row, i, it)
        if 0 <= cur < n:
            self.table.selectColumn(cur)
            self.table.scrollToItem(self.table.item(0, cur))

    def _recompute(self) -> None:
        s = self.s
        if not self.isVisible() or s.common_length() is None:
            return
        try:
            r = fuse_session(s, include_incomplete=True)
        except ValueError:
            return
        self.result = r
        L = r.length
        k = np.arange(L)
        x, y, z = r.xyz_px.T
        used = [i for i in range(len(s.videos)) if r.used[i]]
        angs = {round(s.videos[i].angle_deg % 180, 6) for i in used}
        msg = ""
        if not used:
            msg = "No data yet — click the first frames of a video."
        elif not np.isfinite(x).any() and not np.isfinite(y).any():
            msg = f"x, y undetermined: need ≥2 videos at different angles (have {len(angs)})."
        elif not np.isfinite(y).any():
            msg = "y undetermined: need a second, non-parallel angle."
        cur = self.seq[self.idx][1] if self.seq else None
        self.trace.set_data(k, [("x", x, "x"), ("y", y, "y"), ("z (+deeper)", z, "z")], "px", cursor=cur, message=msg)
        xy_msg = "" if np.isfinite(x).any() and np.isfinite(y).any() else "x/y not yet determined"
        self.xy.set_data(x, y, "px", cur, xy_msg)
        self.xz.set_data(x, z, "px", cur, "" if np.isfinite(x).any() else "x not yet determined")
        self.views_lbl.setText(f"{len(used)} video{'s' if len(used) != 1 else ''} · "
                               f"{len(angs)} angle{'s' if len(angs) != 1 else ''}")
        self._update_table()
