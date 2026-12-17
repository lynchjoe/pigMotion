"""Surface stage 4: a skin line on every synced frame of every video: detect, review, hand-edit.

"Edits re-seed tracking": a hand edit pins its frame; the frames after it up to the next pinned frame
(skin.retrack_plan, forward only) are detected again on a worker thread, seeded by it. Pinned frames are
never written by a job. Frames where tracking failed (their line repeats the previous frame's) are
remembered for this run of the app and marked on the track.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QHeaderView,
                               QProgressBar, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ...session import Stage
from ...skin import retrack_plan, track_skin
from .. import theme
from ..icons import ThemedIcons
from ..imageview import ImageView, pill, pill_rect
from ..jobs import Runner
from ..skinview import Beam, beam_of, draw_beam, draw_skin_line
from ..timeline import SkinTrack
from ..widgets import ElidedLabel, button, card, label, scroll_column
from .base import Page

HIT_PX = 12            # handle / line pick radius (widget px)
MIN_DX = 1.0           # control points keep at least this much image-x between them (session: distinct x)
CHUNK = 12             # frames per partial result of a job (the line appears while the job runs)
INVALIDATING = ("start", "end", "length", "videos", "info")   # change which frame a (video, k) means
UNDO_DEPTH = 100       # hand edits kept for undo (each holds references to one video's lines)


def track_chunked(job, get_frame, ks, seed, settings, done0: int, total: int, emit) -> bool:
    """skin.track_skin over ks in CHUNK-frame pieces, emit({k: points}, lost frames) after each. Same result
    as one call: leading failures (no seed, nothing found yet) are filled with the first line found. Returns
    False if nothing was found at all."""
    last = seed
    waiting: list[int] = []
    lost: list[int] = []
    found = False
    for a in range(0, len(ks), CHUNK):
        if job.cancelled():
            break
        chunk = ks[a:a + CHUNK]
        lines = track_skin(get_frame, chunk, seed=last, settings=settings, cancel=job.cancelled, lost=lost,
                           progress=lambda n, _t, a=a: job.progress(done0 + a + n, total))
        if not lines:
            if not job.cancelled():
                waiting += chunk
            continue
        if waiting:                                   # track_skin: failures before the first success get it
            first = lines[min(lines, key=chunk.index)]
            lines.update({k: list(first) for k in waiting})
            waiting = []
        found = True
        done = [k for k in chunk if k in lines]
        last = lines[done[-1]]
        emit(lines, [k for k in lost if k in lines])
        lost = [k for k in lost if k not in lines]
    return found


class SkinCanvas(ImageView):
    """The frame with its skin line; control points are draggable handles.

    Drag a handle (kept between its neighbours); click on the line to add a handle; click beyond either end
    to extend the line; with fewer than 2 points every click adds one. edited(points) after each completed
    change that leaves a line (>= 2 points)."""
    edited = Signal(object, object)  # [(x, y), ...] ascending x; `key` as it was when the gesture began
    pointPlaced = Signal()           # the first point of a new line (no line yet)
    pressed = Signal()               # a left press on the image (the page stops playback)
    hint = Signal(str)               # why a click did nothing

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points: list[QPointF] = []
        self.pinned = False
        self.sel: int | None = None
        self.editable = True
        self.show_handles = True
        self.badge = ""                  # top-left pill (frame state)
        self.badge_warn = False
        self.beam: Beam | None = None    # drawn when set (axis, origin, rim rays)
        self.key = None                  # what the shown line belongs to (the page's (path, k)); opaque here
        self._drag: int | None = None
        self._drag_key = None            # `key` at press: where the release commits, whatever is shown by then
        self._moved = False
        self.setCursor(Qt.CrossCursor)

    def default_cursor(self):
        return Qt.CrossCursor

    @property
    def dragging(self) -> bool:
        return self._drag is not None

    def set_line(self, points, pinned: bool) -> None:
        """Show another frame's line (drops selection and any half-placed point)."""
        self.points = [QPointF(x, y) for x, y in (points or [])]
        self.pinned = pinned
        self.sel = None
        self._drag = None
        self.update()

    def line(self) -> list[tuple[float, float]]:
        return [(round(q.x(), 2), round(q.y(), 2)) for q in self.points]

    # -- picking ------------------------------------------------------------
    def _hit_handle(self, p: QPointF) -> int | None:
        w = self.to_widget(p)
        best = None
        for j, q in enumerate(self.points):
            a = self.to_widget(q)
            d = math.hypot(a.x() - w.x(), a.y() - w.y())
            if d <= HIT_PX and (best is None or d < best[0]):
                best = (d, j)
        return best[1] if best else None

    def _line_y(self, x: float) -> float | None:
        for a, b in zip(self.points, self.points[1:]):
            if a.x() <= x <= b.x():
                return a.y() + (b.y() - a.y()) * (x - a.x()) / (b.x() - a.x())
        return None

    def _near_line(self, p: QPointF) -> bool:
        """Within HIT_PX (widget) of a segment of the line."""
        w = self.to_widget(p)
        for a, b in zip(self.points, self.points[1:]):
            a, b = self.to_widget(a), self.to_widget(b)
            dx, dy = b.x() - a.x(), b.y() - a.y()
            t = ((w.x() - a.x()) * dx + (w.y() - a.y()) * dy) / max(dx * dx + dy * dy, 1e-9)
            t = min(max(t, 0.0), 1.0)
            if math.hypot(w.x() - a.x() - t * dx, w.y() - a.y() - t * dy) <= HIT_PX:
                return True
        return False

    def _limits(self, j: int) -> tuple[float, float]:
        lo = self.points[j - 1].x() + MIN_DX if j > 0 else 0.0
        hi = self.points[j + 1].x() - MIN_DX if j + 1 < len(self.points) else self.image_size().width() - 1e-3
        return lo, hi

    def _constrain(self, j: int, p: QPointF) -> QPointF:
        p = self.clamp_point(p)
        lo, hi = self._limits(j)
        return QPointF(min(max(p.x(), lo), max(lo, hi)), p.y())

    def _insert(self, p: QPointF) -> int | None:
        """Add a point at p keeping x ascending; None if it would sit within MIN_DX of another."""
        if any(abs(q.x() - p.x()) < MIN_DX for q in self.points):
            return None
        j = sum(q.x() < p.x() for q in self.points)
        self.points.insert(j, QPointF(p))
        return j

    # -- mouse --------------------------------------------------------------
    def on_press(self, p, e) -> None:
        if e.button() != Qt.LeftButton or self._pix is None:
            return
        can = self.editable                           # a press during playback only pauses
        self.pressed.emit()
        if not can:
            return
        self._drag_key = self.key
        j = self._hit_handle(p)
        if j is not None:
            self.sel, self._drag, self._moved = j, j, False
            self.setCursor(Qt.ClosedHandCursor)
        elif not self.in_image(p):
            return
        elif len(self.points) < 2:                     # building a new line point by point
            j = self._insert(self.clamp_point(p))
            if j is None:
                self.hint.emit("The second point needs a different column than the first")
                return
            self.sel, self._drag, self._moved = j, j, True
        elif p.x() < self.points[0].x() or p.x() > self.points[-1].x():
            j = self._insert(self.clamp_point(p))      # extend past either end
            if j is None:
                return
            self.sel, self._drag, self._moved = j, j, True
        elif self._near_line(p):
            y = self._line_y(p.x())
            j = None if y is None else self._insert(QPointF(p.x(), y))
            if j is None:
                self.hint.emit("There is already a handle here: drag it")
                return
            self.sel, self._drag, self._moved = j, j, True
        else:
            self.sel = None
            self.hint.emit("Drag a handle, click on the line to add one, or click beyond either end to extend it")
        self.update()

    def on_move(self, p, e) -> None:
        if self._drag is not None and not 0 <= self._drag < len(self.points):
            self._drag = None                         # the line was replaced under the gesture
        if self._drag is not None:
            q = self._constrain(self._drag, p)
            if q != self.points[self._drag]:
                self.points[self._drag] = q
                self._moved = True
        elif not self._space:
            self.setCursor(Qt.OpenHandCursor if self.editable and self._hit_handle(p) is not None else Qt.CrossCursor)
        self.update()

    def on_release(self, p, e) -> None:
        if e.button() != Qt.LeftButton or self._drag is None:
            return
        self._drag = None
        self.setCursor(Qt.CrossCursor)
        if self._moved and len(self.points) >= 2:
            self.edited.emit(self.line(), self._drag_key)
        elif self._moved:
            self.pointPlaced.emit()
        self.update()

    def delete_selected(self) -> bool:
        """Remove the selected handle; a line keeps at least 2 (a lone first point may go)."""
        if self._drag is not None:
            return False
        if self.sel is None or not 0 <= self.sel < len(self.points):
            self.hint.emit("Click a handle to select it, then Delete removes it")
            return False
        if len(self.points) == 2:
            self.hint.emit("A line needs 2 points: use Clear line to start over")
            return False
        del self.points[self.sel]
        self.sel = None
        if len(self.points) >= 2:
            self.edited.emit(self.line(), self.key)
        self.update()
        return True

    # -- painting -----------------------------------------------------------
    def paint_overlay(self, p: QPainter) -> None:
        if self.beam is not None:
            draw_beam(p, self, self.beam, arc=False)
        col = QColor(theme.OVERLAY["mark_alt" if self.pinned else "mark"])
        draw_skin_line(p, self, self.points, col)
        if self.show_handles and self.editable:
            p.save()
            p.setRenderHint(QPainter.Antialiasing)
            for j, q in enumerate(self.points):
                w = self.to_widget(q)
                sel = j == self.sel
                p.setPen(QPen(QColor(0, 0, 0, 220), 1.6))
                p.setBrush(QColor("white") if sel else col)
                p.drawEllipse(w, 6.0 if sel else 4.2, 6.0 if sel else 4.2)
                if sel:
                    p.setPen(QPen(col, 2.0))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(w, 9.0, 9.0)
            p.restore()
        if self.badge:
            f = theme.ui_font(12, bold=True)
            v = self.view_rect()
            fg = QColor(theme.OVERLAY["mark_alt"]) if (self.pinned or self.badge_warn) else QColor("white")
            pill(p, pill_rect(f, self.badge, v.left() + 12, v.top() + 10, h=24), self.badge, f, fg=fg,
                 bg=QColor(0, 0, 0, 190))


class SegmentPage(Page):
    stage = Stage.SEGMENT
    instruction_text = ("Detect the skin line, play the breath to review it, and fix frames by hand: drag a handle, "
                        "click the line to add one. An edited frame is pinned and re-seeds the frames after it.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.cur: int | None = None
        self.k = 0
        self._shown: tuple[str, int] | None = None    # (path, k) whose line is on the canvas
        self.playing = False
        self._awaiting: tuple[str, int] | None = None
        self.undo_stack: list[dict] = []         # per hand edit: that video's lines and pins before it (_record)
        self.job_error = ""                      # why the last job stopped; shown until the next one starts
        # background detection: per video path, None = every unpinned frame, else the edited frames whose
        # dependent frames must be tracked again
        self._todo: dict[str, set[int] | None] = {}
        self._seg_done: dict[str, set[tuple]] = {}
        self._cleared: set[tuple[str, int]] = set()   # frames emptied on purpose: no job refills them
        self.lost: dict[str, set[int]] = {}           # per path: frames whose line repeats the previous one
        self._job_lost: dict[str, set[int]] = {}
        self._token: int | None = None
        self._job_kind = ""
        self._job_found: dict[str, bool] = {}
        self._job_frames = 0
        self._icons = ThemedIcons()
        self.runner = Runner(self, "skin")
        self.runner.progress.connect(self._on_progress)
        self.runner.partial.connect(self._on_partial)
        self.runner.finished.connect(self._on_finished)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        ctrl.frames.frameReady.connect(self._on_frame)
        ctrl.changed.connect(self._on_changed_any)
        theme.manager().changed.connect(self._on_theme)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = SkinCanvas()
        self.canvas.edited.connect(self.apply_edit)
        self.canvas.pointPlaced.connect(self._point_placed)
        self.canvas.pressed.connect(self.stop)
        self.canvas.hint.connect(self.ctrl.message)
        root.addWidget(self.canvas, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        c, lay = card(None, margins=12, spacing=6)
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
        self.track = SkinTrack()
        self.track.frameClicked.connect(self._track_clicked)
        lay.addWidget(self.track)
        bar = QHBoxLayout()
        bar.setSpacing(3)
        self.tbtn: dict[str, QToolButton] = {}
        for name, tip, fn in (("to_start", "First frame (Home)", lambda: self.go(0)),
                              ("step_back", "Back 1 frame (←)", lambda: self.step(-1)),
                              ("play", "Play / pause the breath with the line overlaid (Space)", self.toggle_play),
                              ("step_fwd", "Forward 1 frame (→)", lambda: self.step(1)),
                              ("to_end", "Last frame (End)", lambda: self.go(10**9))):
            b = QToolButton()
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.setFixedSize(32, 30)
            b.setIconSize(QSize(18, 18))
            self._icons.bind(b, name)
            b.clicked.connect(fn)
            bar.addWidget(b)
            self.tbtn[name] = b
        bar.addSpacing(8)
        self.frame_lbl = label("", "readout")
        self.frame_lbl.setFont(theme.mono_font(13))
        bar.addWidget(self.frame_lbl)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.state_lbl = label("", "small", wrap=True)
        lay.addWidget(self.state_lbl)
        self.skip_btn = button("Next without line", tip="Jump to the next frame without a skin line (N)")
        self.clear_btn = button("Clear line", tip="Empty this frame, then click the skin line point by point")
        self.reset_btn = button("Reset to auto", tip="Unpin this frame and detect it again from the pinned frame "
                                                     "before it (with the frames it seeded)")
        self.undo_btn = button("Undo", tip="Undo the last hand edit (⌘/Ctrl+Z)")
        self.del_btn = button("Delete point", tip="Remove the selected handle (Delete)")
        self._icons.bind(self.skip_btn, "skip")
        self._icons.bind(self.undo_btn, "undo")
        for btns in (((self.clear_btn, self.clear_line), (self.reset_btn, self.reset_auto),
                      (self.del_btn, self.delete_handle)),
                     ((self.skip_btn, self.next_unsegmented), (self.undo_btn, self.undo))):
            ed = QHBoxLayout()
            ed.setSpacing(6)
            for b, fn in btns:
                b.setFocusPolicy(Qt.NoFocus)
                b.setIconSize(QSize(14, 14))
                b.clicked.connect(fn)
                ed.addWidget(b)
            ed.addStretch(1)
            lay.addLayout(ed)
        self.cone_chk = QCheckBox("Show beam cone")
        self.cone_chk.setFocusPolicy(Qt.NoFocus)
        self.cone_chk.setChecked(QSettings().value("show_beam_cone", "true") != "false")
        self.cone_chk.toggled.connect(self._cone_toggled)
        lay.addWidget(self.cone_chk)
        side.addWidget(c)

        c, lay = card("Detect skin", margins=12, spacing=6)
        self.detect_hint = label("", "small", wrap=True)
        lay.addWidget(self.detect_hint)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.detect_btn = button("Detect this video", accent=True, big=True,
                                 tip="Track the skin line through every frame of this video; hand-edited frames "
                                     "are kept and seed the frames around them")
        self.detect_all_btn = button("Detect all videos", big=True,
                                     tip="The same for every video (a few seconds each)")
        for b in (self.detect_btn, self.detect_all_btn):
            b.setFocusPolicy(Qt.NoFocus)
            row.addWidget(b)
        self.detect_btn.clicked.connect(lambda: self.detect())
        self.detect_all_btn.clicked.connect(lambda: self.detect(all_videos=True))
        row.addStretch(1)
        lay.addLayout(row)
        self.job_row = QWidget()
        jr = QHBoxLayout(self.job_row)
        jr.setContentsMargins(0, 0, 0, 0)
        jr.setSpacing(8)
        self.job_bar = QProgressBar()
        self.job_bar.setTextVisible(False)
        jr.addWidget(self.job_bar, 1)
        self.job_lbl = label("", "small")
        jr.addWidget(self.job_lbl)
        self.cancel_btn = button("Cancel")
        self.cancel_btn.setFocusPolicy(Qt.NoFocus)
        self.cancel_btn.clicked.connect(self.cancel_job)
        jr.addWidget(self.cancel_btn)
        lay.addWidget(self.job_row)
        self.job_row.setVisible(False)
        self.error_lbl = label("", "error", wrap=True)
        lay.addWidget(self.error_lbl)
        self.error_lbl.setVisible(False)
        self.det_toggle = button("▸ Detector settings", flat=True)
        self.det_toggle.setFocusPolicy(Qt.NoFocus)
        self.det_toggle.clicked.connect(lambda: self.set_detector_open(not self.det_body.isVisible()))
        lay.addWidget(self.det_toggle, 0, Qt.AlignLeft)
        self.det_body = QWidget()
        g = QGridLayout(self.det_body)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        self.spins: dict[str, QDoubleSpinBox] = {}
        for r, (field, text, lo, hi, step, suffix, tip) in enumerate((
                ("band_px", "Search band", 4, 400, 2, " px", "Each frame's line is searched within ± this of the "
                 "previous frame's line. Wider follows faster motion, narrower stays on the same interface."),
                ("min_contrast", "Minimum contrast", 1, 200, 1, "", "Grey levels (0–255) the tissue must exceed the "
                 "water standoff by. Lower finds faint skin, higher ignores noise."),
                ("thickness_px", "Ignore thinner than", 4, 400, 2, " px", "Bright structures thinner than this "
                 "(text, the probe-face arc, reverberation lines) are not skin."))):
            g.addWidget(label(text, "small"), r, 0)
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(0)
            sp.setSuffix(suffix)
            sp.setToolTip(tip)
            sp.setKeyboardTracking(False)
            sp.setFixedWidth(96)
            sp.valueChanged.connect(lambda v, f=field: self._setting_changed(f, v))
            sp.editingFinished.connect(lambda: self.canvas.setFocus())
            g.addWidget(sp, r, 1)
            self.spins[field] = sp
        self.redetect_btn = button("Re-detect this video", tip="Apply the settings to this video's frames that are "
                                                               "not hand-edited")
        self.redetect_btn.setFocusPolicy(Qt.NoFocus)
        self.redetect_btn.clicked.connect(lambda: self.detect())
        g.addWidget(self.redetect_btn, 3, 0, 1, 2, Qt.AlignLeft)
        g.setColumnStretch(0, 1)
        lay.addWidget(self.det_body)
        self.det_body.setVisible(False)
        side.addWidget(c)

        c, lay = card("Videos", margins=12, spacing=6)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Angle", "Skin lines", "Hand-edited"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setFont(theme.ui_font(12))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(120)
        self.table.cellClicked.connect(lambda r, _c: self.load(r))
        lay.addWidget(self.table, 1)
        side.addWidget(c, 1)
        side.addWidget(label("Scroll to zoom · right-drag to pan · auto lines are cyan, hand-edited ones yellow",
                             "small", wrap=True))
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        self.side = scroll_column(sw, 404)
        root.addWidget(self.side)

    # -- state ----------------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        """A detection / re-tracking job is running or queued."""
        return self._token is not None

    def _path(self, i: int) -> str:
        return self.s.videos[i].path

    def _index(self, path: str) -> int | None:
        for i, v in enumerate(self.s.videos):
            if v.path == path:
                return i
        return None

    def _n(self, i: int | None = None) -> int:
        i = self.cur if i is None else i
        return 0 if i is None or i >= len(self.s.videos) else (self.s.data_length(i) or 0)

    def _on_changed_any(self, tag: str) -> None:
        if tag in INVALIDATING:              # (video, k) now means another frame: nothing queued still applies
            self._abort_jobs()
            self.undo_stack.clear()
            self._cleared.clear()
            self.lost.clear()
            if tag == "videos":                       # indices re-sorted
                self.cur = None
                if self.isVisible():
                    self.enter()

    def _on_theme(self) -> None:
        if self.isVisible():
            self._update_side()

    def on_reset(self) -> None:
        self.stop()
        self._abort_jobs()
        self.undo_stack.clear()
        self._cleared.clear()
        self.lost.clear()
        self.job_error = ""
        self.cur, self.k = None, 0

    def shutdown(self) -> None:
        self._timer.stop()
        self.runner.shutdown()

    def enter(self) -> None:
        s = self.s
        n = len(s.videos)
        if not n:
            return
        if self.cur is None or self.cur >= n:
            todo = [i for i in range(n) if s.unsegmented(i)]
            self.cur = (todo or [0])[0]
        for f, sp in self.spins.items():
            sp.blockSignals(True)
            sp.setValue(getattr(s.skin, f))
            sp.blockSignals(False)
        self.k = min(self.k, max(self._n() - 1, 0))
        self.show_current()
        self.canvas.setFocus()

    def leave(self) -> None:
        self.stop()

    def refresh(self, tag: str) -> None:
        if tag in INVALIDATING or tag == "angles":
            if self.cur is None or self.cur >= len(self.s.videos):
                self.enter()
                return
            self.k = min(self.k, max(self._n() - 1, 0))
            self.show_current()
        elif tag == "theme":
            self._update_side()
        else:
            self._sync_overlay()
            self._update_side()

    # -- navigation -----------------------------------------------------------------------------
    def load(self, i: int) -> None:
        if not 0 <= i < len(self.s.videos):
            return
        self.stop()
        self.cur = i
        self.k = min(self.k, max(self._n() - 1, 0))
        self.show_current()
        self.canvas.setFocus()

    def go(self, k: int) -> None:
        n = self._n()
        if not n:
            return
        self.k = min(max(int(k), 0), n - 1)
        self.show_current()

    def step(self, d: int) -> None:
        self.stop()
        self.go(self.k + d)

    def _track_clicked(self, k: int) -> None:
        self.stop()
        self.go(k)

    def next_unsegmented(self) -> None:
        """Next frame without a line: this video after the current frame (wrapping), then the next videos."""
        s = self.s
        n = len(s.videos)
        if self.cur is None or not n:
            return
        self.stop()
        here = s.unsegmented(self.cur)
        order = [(self.cur, [k for k in here if k > self.k])]
        order += [((self.cur + d) % n, s.unsegmented((self.cur + d) % n)) for d in range(1, n)]
        order += [(self.cur, [k for k in here if k < self.k])]
        for i, miss in order:
            if miss:
                self.cur, self.k = i, miss[0]
                self.show_current()
                return
        self.ctrl.message.emit("This is the only frame without a skin line" if self.k in here else
                               "Every frame has a skin line")

    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
            return
        src = self.ctrl.source(self.cur) if self.cur is not None else None
        n = self._n()
        if src is None or n < 2:
            return
        if self.k >= n - 1:
            self.go(0)
        self.playing = True
        self._icons.set(self.tbtn["play"], "pause")
        self.canvas.show_handles = self.canvas.editable = False
        self.canvas.update()
        self._timer.start(int(1000 / (src.fps or 30)))

    def stop(self) -> None:
        if not self.playing:
            return
        self.playing = False
        self._timer.stop()
        self._icons.set(self.tbtn["play"], "play")
        self.canvas.show_handles = self.canvas.editable = True
        self._awaiting = None
        self.show_current()

    def _tick(self) -> None:
        if self._awaiting is not None:        # frame-paced: never run ahead of the decoder
            return
        if self.k >= self._n() - 1:
            self.stop()
            return
        self.k += 1
        self.show_current()

    # -- display --------------------------------------------------------------------------------
    def _sync_overlay(self) -> None:
        """Line, pin state, badge and beam of the current frame onto the canvas (not while a handle is held)."""
        s, c = self.s, self.canvas
        if self.cur is None or self.cur >= len(s.videos) or c.dragging:
            return
        v = s.videos[self.cur]
        pts = v.profiles.get(self.k)
        same = self._shown == (v.path, self.k)
        pending = pts is None and len(c.points) == 1 and same     # first point of a new line: canvas only
        if not pending and (not same or c.line() != [tuple(q) for q in (pts or [])]):
            sel = c.sel if same else None
            c.set_line(pts, self.k in v.pinned)
            c.sel = sel if sel is not None and sel < len(c.points) else None
        c.pinned = self.k in v.pinned
        self._shown = c.key = (v.path, self.k)
        if pts is None:
            c.badge, c.badge_warn = ("1 point placed · click the next point on the skin" if pending else
                                     "No skin line on this frame · Detect skin, or click along the skin"), True
        else:
            lost = self.k not in v.pinned and self.k in self.lost.get(v.path, ())
            c.badge, c.badge_warn = ("Hand-edited · pinned" if self.k in v.pinned else
                                     "Tracking lost · line copied from the previous frame" if lost else ""), lost
        b = beam_of(s) if self.cone_chk.isChecked() else None
        c.beam = b if b is not None and b.alpha_deg is not None else None
        c.update()

    def show_current(self) -> None:
        s = self.s
        L = s.common_length()
        c = self.canvas
        if self.cur is None or self.cur >= len(s.videos) or not L:
            self._shown = c.key = None
            c.placeholder = "Set start frames first"
            c.set_line(None, False)
            c.badge = ""
            c.set_image(None)
            self.track.set_data(0, 0, (), (), None)
            return
        i, k = self.cur, self.k
        v = s.videos[i]
        n = self._n(i)
        src = self.ctrl.source(i)
        if src is None or not n:
            self._shown = c.key = None
            c.placeholder = f"{v.name} is not loaded (missing or unreadable). Fix it on the Import page."
            c.set_line(None, False)
            c.badge = ""
            c.set_image(None)
            self._update_side()
            return
        f = s.video_frame(i, k)
        img = self.ctrl.frames.peek(v.path, f)
        if img is None:
            self._awaiting = (v.path, f)
            self.ctrl.frames.request("segment", v.path, f)
            if self.playing and c._pix is not None:    # keep the previous picture and its line until it decodes
                return
            th = self.ctrl.thumbs(i)
            if th:
                c.set_image(th[f], QSize(src.width, src.height))
        else:
            self._awaiting = None
            c.set_image(img)
        self._show_frame_state(i, k, f, n, L)
        ahead = [s.video_frame(i, kk) for kk in range(k + 1, min(k + 5, n))]
        self.ctrl.frames.prefetch(v.path, ahead)

    def _show_frame_state(self, i: int, k: int, f: int, n: int, L: int) -> None:
        v = self.s.videos[i]
        self.canvas.caption = (f"{self.ctrl.angle_label(i)}  ·  slice {k + 1}/{L}"
                               + (f" (file ends at {n})" if n < L else "") + f"  ·  frame {f}  ·  {v.name}")
        self.canvas.editable = not self.playing
        self._sync_overlay()
        self._update_side()

    def _on_frame(self, channel: str, path: str, frame: int, img: QImage) -> None:
        if channel != "segment" or self.cur is None or self.cur >= len(self.s.videos):
            return
        v = self.s.videos[self.cur]
        if v.start is None or path != v.path or frame != v.start + self.k:
            return
        self._awaiting = None
        self.canvas.set_image(img)
        L = self.s.common_length()
        if L:
            self._show_frame_state(self.cur, self.k, frame, self._n(), L)

    def state_text(self) -> str:
        """One line about the current frame (also used by tests)."""
        s = self.s
        if self.cur is None or self.cur >= len(s.videos):
            return ""
        v = s.videos[self.cur]
        pts = v.profiles.get(self.k)
        if pts is None:
            return "No skin line on this frame."
        if self.job_error and self.k not in v.pinned:
            return f"{self.job_error} — this line may be out of date."
        kind = "Hand-edited (pinned): never re-detected" if self.k in v.pinned else "Auto-detected"
        if self.k not in v.pinned and self.k in self.lost.get(v.path, ()):
            kind = "Tracking lost here: the line repeats the previous frame's"
        return f"{kind} · {len(pts)} handles · x {pts[0][0]:.0f}–{pts[-1][0]:.0f} px"

    def _update_side(self) -> None:
        s = self.s
        nv = len(s.videos)
        L = s.common_length() or 0
        if self.cur is None or self.cur >= nv:
            return
        i, k = self.cur, self.k
        v = s.videos[i]
        n = self._n(i)
        self.angle_lbl.setText(self.ctrl.angle_label(i))
        self.vid_lbl.setText(f"Video {i + 1} of {nv}")
        self.name_lbl.set_text(v.name, v.path)
        done, total = s.segment_progress()
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        have = n - len(s.unsegmented(i))
        self.prog_lbl.setText(f"{have}/{n} lines · all videos {done}/{total}")
        lost = self.lost.get(v.path, set()) & set(v.profiles) - v.pinned
        self.track.set_data(L, n, v.profiles.keys(), v.pinned, k, lost)
        fps = v.fps or 30.0
        self.frame_lbl.setText(f"{k + 1:>3}/{n} · {k / fps:5.2f} s")
        if self.playing:                     # per frame: the track and the readout only
            return
        has = k in v.profiles
        txt = self.state_text()
        self.state_lbl.setText(txt)
        self.clear_btn.setEnabled(has or bool(self.canvas.points))
        self.reset_btn.setEnabled(k in v.pinned or not has)
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.del_btn.setEnabled(len(self.canvas.points) > 2 or (not has and bool(self.canvas.points)))
        beam = beam_of(s)
        can_cone = beam is not None and beam.alpha_deg is not None
        self.cone_chk.setEnabled(can_cone)
        self.cone_chk.setToolTip("The cone from the array rim to the origin, drawn on the frame" if can_cone else
                                 "Needs the origin (Origin), the scale (Scale) and the aperture diameter (Volume)")
        missing_here = len(s.unsegmented(i))
        missing_all = total - done
        accent = bool(missing_here)
        if self.detect_btn.property("accent") != accent:
            self.detect_btn.setProperty("accent", accent)
            self.detect_btn.style().unpolish(self.detect_btn)
            self.detect_btn.style().polish(self.detect_btn)
        if not total:
            hint = ""
        elif missing_here == n:
            hint = "This video has no skin lines yet. Detect proposes one on every frame; then review and fix."
        elif missing_here:
            hint = f"{missing_here} frame{'s' if missing_here != 1 else ''} of this video have no line yet."
        elif missing_all:
            hint = f"This video is done; {missing_all} frames of other videos have no line yet."
        else:
            hint = "Every frame has a skin line. Detect again re-tracks the frames that are not hand-edited."
        self.detect_hint.setText(hint)
        self.error_lbl.setText(self.job_error + (" Detect again, or fix the frames by hand." if self.job_error else ""))
        self.error_lbl.setVisible(bool(self.job_error))
        self.skip_btn.setEnabled(bool(missing_all))
        self.detect_btn.setEnabled(n > 0)
        self.table.setRowCount(nv)
        for r, vv in enumerate(s.videos):
            nn = self._n(r)
            hv = nn - len(s.unsegmented(r))
            for col, t in enumerate((self.ctrl.angle_label(r), "✓" if nn and hv == nn else f"{hv}/{nn}",
                                     f"{len(vv.pinned)}" if vv.pinned else "—")):
                it = QTableWidgetItem(t)
                it.setTextAlignment((Qt.AlignLeft if col == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                it.setToolTip(f"{vv.name}: {hv}/{nn} frames with a skin line, {len(vv.pinned)} hand-edited\n"
                              "Click to show this video")
                if col == 1 and t == "✓":
                    it.setForeground(theme.color("success"))
                self.table.setItem(r, col, it)
        self.table.selectRow(i)

    def _cone_toggled(self, on: bool) -> None:
        QSettings().setValue("show_beam_cone", "true" if on else "false")
        self._sync_overlay()

    def set_detector_open(self, on: bool) -> None:
        self.det_body.setVisible(on)
        self.det_toggle.setText(("▾" if on else "▸") + " Detector settings")

    def _setting_changed(self, field: str, v: float) -> None:
        if getattr(self.s.skin, field) != v:
            setattr(self.s.skin, field, float(v))
            self.ctrl.touch("skin")

    # -- hand edits -----------------------------------------------------------------------------
    def _editable_now(self) -> bool:
        return self.cur is not None and self.cur < len(self.s.videos) and self._n() > 0 and not self.playing

    def _record(self, i: int, k: int) -> None:
        """Push the undo entry of a hand edit about to be made on frame k of video i: every line and pin of
        that video as they are now (the re-track will overwrite the frames after k), and what was still
        queued for it. Undo puts exactly this back, without detecting anything."""
        v = self.s.videos[i]
        self.undo_stack.append({
            "path": v.path, "k": k, "profiles": dict(v.profiles), "pinned": set(v.pinned),
            "lost": set(self.lost.get(v.path, ())), "cleared": {c for c in self._cleared if c[0] == v.path},
            "queued": v.path in self._todo, "todo": (None if self._todo.get(v.path) is None
                                                     else set(self._todo[v.path]))})
        del self.undo_stack[:-UNDO_DEPTH]

    def apply_edit(self, points, key=None) -> None:
        """A hand edit: stored pinned; the frames after it up to the next pin are tracked again from it.
        key = (path, k) the gesture began on (default: the frame shown)."""
        if self.playing:
            return
        i, k = self.cur, self.k
        if key is not None:
            i, k = self._index(key[0]), key[1]
        if i is None or i >= len(self.s.videos) or not 0 <= k < self._n(i):
            return
        v = self.s.videos[i]
        try:
            new = sorted((round(float(x), 2), round(float(y), 2)) for x, y in points)
        except (TypeError, ValueError):
            return
        if v.profiles.get(k) == new and k in v.pinned:
            return
        self._record(i, k)
        try:
            self.s.set_profile(i, k, new, pinned=True)
        except (ValueError, IndexError) as e:
            self.undo_stack.pop()
            self.ctrl.message.emit(f"Line not stored: {e}")
            self._sync_overlay()
            return
        self.lost.get(v.path, set()).discard(k)
        self._cleared.discard((v.path, k))
        self._queue(i, k)
        self.ctrl.touch("profiles")
        self._sync_overlay()
        self._update_side()

    def _point_placed(self) -> None:
        self._sync_overlay()
        self._update_side()

    def clear_line(self) -> None:
        """Empty the current frame; the next clicks build a new line point by point."""
        if not self._editable_now() or self.canvas.dragging:
            return
        i, k = self.cur, self.k
        self.canvas.points, self.canvas.sel = [], None
        if self.s.get_profile(i, k) is not None:
            self._record(i, k)
            self.s.remove_profile(i, k)
            self._cleared.add((self._path(i), k))
            self.ctrl.touch("profiles")
        self._sync_overlay()
        self._update_side()

    def reset_auto(self) -> None:
        """Unpin the current frame and detect it, and the frames after it up to the next pin, again from the
        frame before it as that is now (skin.retrack_plan): no earlier frame changes."""
        if not self._editable_now() or self.canvas.dragging:
            return
        i, k = self.cur, self.k
        v = self.s.videos[i]
        self._record(i, k)
        v.pinned.discard(k)
        self.canvas.points = [] if k not in v.profiles else self.canvas.points
        self._cleared.discard((v.path, k))
        self._queue(i, k)
        self.ctrl.touch("profiles")
        self._sync_overlay()
        self._update_side()

    def delete_handle(self) -> None:
        if self._editable_now() and self.canvas.delete_selected():
            self._sync_overlay()
            self._update_side()

    def undo(self) -> None:
        """Put the last edited video back exactly as it was before that edit: its lines, its pins, and what
        was still queued for it then. Nothing is detected unless something was queued."""
        if self.canvas.dragging:
            return
        self.stop()
        while self.undo_stack:
            e = self.undo_stack.pop()
            path, k = e["path"], e["k"]
            i = self._index(path)
            if i is None or k >= self._n(i):
                continue
            v = self.s.videos[i]
            n = self._n(i)
            v.profiles = {kk: pts for kk, pts in e["profiles"].items() if kk < n}
            v.pinned = {kk for kk in e["pinned"] if kk in v.profiles}
            self.lost[path] = set(e["lost"])
            self._cleared = {c for c in self._cleared if c[0] != path} | e["cleared"]
            self._seg_done.pop(path, None)
            if e["queued"]:
                self._todo[path] = None if e["todo"] is None else set(e["todo"])
            else:
                self._todo.pop(path, None)
            self.cur, self.k = i, k
            self.canvas.points = []
            if self.busy or self._todo:
                self._start_job()             # drops this edit's re-track; resumes what was queued before it
            self.ctrl.touch("profiles")
            self.show_current()
            self.ctrl.message.emit(f"Undid the edit of slice {k + 1}")
            return
        self.ctrl.message.emit("Nothing to undo")

    # -- background jobs ------------------------------------------------------------------------
    def detect(self, all_videos: bool = False) -> None:
        """Track the skin through every unpinned frame of the current video (or all videos)."""
        s = self.s
        which = range(len(s.videos)) if all_videos else ([self.cur] if self.cur is not None else [])
        which = [i for i in which if self._n(i) and self.ctrl.source(i) is not None]
        if not which:
            return
        try:
            s.skin.validate()
        except ValueError as e:
            self.ctrl.message.emit(f"Detector settings: {e}")
            return
        for i in which:
            p = self._path(i)
            self._todo[p] = None
            self._seg_done.pop(p, None)
            self._cleared = {c for c in self._cleared if c[0] != p}
            self.undo_stack = [e for e in self.undo_stack if e["path"] != p]   # a bulk re-detect is not undoable
        self._job_kind = "Detecting"
        self._start_job()

    def _queue(self, i: int, k: int) -> None:
        """Frame k of video i was edited / unpinned: re-track what depends on it (restarts a running job)."""
        p = self._path(i)
        if p not in self._todo or self._todo[p] is not None:
            self._todo.setdefault(p, set()).add(k)
        self._seg_done.pop(p, None)
        if not self.busy:
            self._job_kind = "Re-tracking"
        self._start_job()

    def _segments(self) -> list[tuple]:
        """(path, source, start frame, seed points | None, [k...], key) for everything queued and not done."""
        s = self.s
        out = []
        for p, changed in list(self._todo.items()):
            i = self._index(p)
            src = self.ctrl.source(i) if i is not None else None
            n = self._n(i) if i is not None else 0
            if src is None or not n:
                self._todo.pop(p)
                continue
            v = s.videos[i]
            if changed is None:
                plan = retrack_plan(v.pinned, n)
            else:                                     # pinned (edited) frames first; a reset frame inside one
                plan, covered = [], set()             # of their stretches is tracked with it
                for c in sorted(changed, key=lambda c: (c not in v.pinned, c)):
                    for seed, ks in retrack_plan(v.pinned, n, changed=c):
                        if ks and ks[0] not in covered:
                            covered.update(ks)
                            plan.append((seed, ks))
            done = self._seg_done.get(p, set())
            for seed, ks in plan:
                key = (seed, ks[0], ks[-1])
                ks = [k for k in ks if (p, k) not in self._cleared]
                if key in done or not ks:
                    continue
                # the seed frame's line as it is now: a pin, or after a reset just the frame before
                line = None if seed is None else v.profiles.get(seed)
                out.append((p, src, v.start, None if line is None else list(line), ks, key))
        return out

    def _start_job(self) -> None:
        segs = self._segments()
        if not segs:
            self._todo.clear()
            if self.busy:
                self.runner.cancel()
                self._finish_job()
            return
        settings = type(self.s.skin)(**vars(self.s.skin))     # the worker's own copy
        total = sum(len(sg[4]) for sg in segs)
        self.job_error = ""
        self._job_found = {}
        self._job_lost = {}
        self._job_frames = 0

        def run(job):
            done = 0
            for path, src, start, seed, ks, key in segs:
                if job.cancelled():
                    return False
                found = track_chunked(job, lambda k: src.get_frame(start + k), ks, seed, settings, done, total,
                                      lambda lines, lost, path=path: job.partial((path, None, (lines, lost))))
                if job.cancelled():
                    return False
                done += len(ks)
                job.partial((path, key, {} if found else None))
            return True

        self._token = self.runner.start(run)
        self.job_bar.setRange(0, total)
        self.job_bar.setValue(0)
        self.job_lbl.setText(f"{self._job_kind} 0/{total}")
        self.job_row.setVisible(True)
        self._update_side()

    def _on_progress(self, token: int, done: int, total: int) -> None:
        if token == self._token:
            self.job_bar.setValue(done)
            self.job_lbl.setText(f"{self._job_kind} {done}/{total}")

    def _on_partial(self, token: int, payload) -> None:
        if token != self._token:
            return
        path, key, lines = payload
        i = self._index(path)
        if i is None:
            return
        if key is not None:                           # a whole segment finished
            self._seg_done.setdefault(path, set()).add(key)
            self._job_found[path] = self._job_found.get(path, False) or lines is not None
            return
        v = self.s.videos[i]
        n = self._n(i)
        lines, lost = lines
        marks = self.lost.setdefault(path, set())
        for k, pts in lines.items():
            if k in v.pinned or k >= n or (path, k) in self._cleared:
                continue
            try:
                self.s.set_profile(i, k, pts)
                self._job_frames += 1
            except (ValueError, IndexError):
                continue
            marks.discard(k)
            if k in lost:
                marks.add(k)
                self._job_lost.setdefault(path, set()).add(k)
        self.ctrl.touch("profiles")                   # saved at most once a second while the job runs

    def _on_finished(self, token: int, result, err: str) -> None:
        if token != self._token:
            return
        if result or err:                             # a job that raised is not retried by the next edit
            self._todo.clear()
            self._seg_done.clear()
        if err:
            self.job_error = f"Detection stopped: {err}."
        self._finish_job(err=err, complete=bool(result))

    def _finish_job(self, err: str = "", complete: bool = True) -> None:
        self._token = None
        self.job_row.setVisible(False)
        nothing = [p for p, ok in self._job_found.items() if not ok]
        self.ctrl.commit("profiles")                  # and once when it ends
        lost = self.lost_text(self._job_lost)
        if err:
            self.ctrl.message.emit(self.job_error)
        elif lost:
            self.ctrl.message.emit(lost)
        elif nothing:
            names = ", ".join(self.s.videos[i].name for i in (self._index(p) for p in nothing) if i is not None)
            self.ctrl.message.emit(f"No skin line found in {names}: adjust the detector settings, or click the "
                                   "line by hand")
        elif complete:
            self.ctrl.message.emit(f"{self._job_kind} done: {self._job_frames} frames")
        else:
            self.ctrl.message.emit(f"Cancelled; {self._job_frames} frames kept")
        if self.isVisible():
            self._sync_overlay()
            self._update_side()

    def lost_text(self, lost: dict[str, set[int]] | None = None) -> str:
        """Notice for frames whose own detection failed (default: every one remembered this run)."""
        parts = []
        for path, ks in (self.lost if lost is None else lost).items():
            if ks:
                name = path.rsplit("/", 1)[-1]
                parts.append(f"{name}: tracking lost on {len(ks)} frame{'s' if len(ks) != 1 else ''} "
                             f"(first: slice {min(ks) + 1})")
        return "" if not parts else ("; ".join(parts) + " — those frames repeat the previous line; check and "
                                     "correct one")

    def cancel_job(self) -> None:
        """User cancel: lines found so far stay; nothing else queued runs."""
        if self.busy:
            self._todo.clear()
            self._seg_done.clear()
            self.runner.cancel()

    def _abort_jobs(self) -> None:
        """Drop the running job and its results (the frames it was reading no longer mean the same)."""
        self._todo.clear()
        self._seg_done.clear()
        if self.busy:
            self.runner.cancel()
            self._token = None
            self.job_row.setVisible(False)

    def shortcut(self, name: str) -> bool:
        if self.canvas.dragging:                      # a held handle owns the frame: no navigation, no undo
            return True
        acts = {"left": lambda: self.step(-1), "right": lambda: self.step(1),
                "shift_left": lambda: self.step(-10), "shift_right": lambda: self.step(10),
                "home": lambda: self.step(-10**9), "end": lambda: self.step(10**9), "space": self.toggle_play,
                "next_unclicked": self.next_unsegmented, "delete": self.delete_handle, "undo": self.undo}
        if name in acts:
            acts[name]()
            return True
        return False
