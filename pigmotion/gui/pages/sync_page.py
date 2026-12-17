"""Stages 2-3: scrub each video and mark its first-inhalation (start) or last-exhalation (end) frame.

Marked videos drop into the TrackStack at the bottom, slid so their start frames align.
"""
from __future__ import annotations

import statistics

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QHBoxLayout, QSplitter, QToolButton, QVBoxLayout, QWidget

from ...session import HIDDEN, Session, Stage
from .. import theme, widgets
from ..controller import lost_words
from ..icons import ThemedIcons
from ..imageview import ImageView
from ..timeline import ScrubTimeline, StackRow, TrackStack
from ..widgets import ElidedLabel, Segmented, button, card, label
from .base import Page

SHORT_FRACTION = 0.6   # warn when a picked slice is below this fraction of the other slices' median


def _apply_undo(s: Session, e: dict) -> int:
    """Revert one mark's delta on s; returns clicks the restored length would prune (0 = safe)."""
    i = e["i"]
    if e["field"] == "use_end":
        s.use_end_frames = e["before"]
    else:
        v = s.videos[i]
        setattr(v, e["field"], e["before"])
        if e["field"] == "start" and e.get("end_before") is not None:
            v.end = e["end_before"]                      # a start mark may have cleared the end
    for j, removed in e["removed"].items():             # only what the mark discarded
        v = s.videos[j]
        for k, m in removed.items():
            if m == HIDDEN:
                v.clicks.pop(k, None)
                v.hidden.add(k)
            else:
                v.hidden.discard(k)
                v.clicks[k] = m
    for j, (profiles, pinned) in e.get("profiles_removed", {}).items():   # surface: the skin lines it dropped
        s.videos[j].profiles.update(profiles)
        s.videos[j].pinned |= pinned
    return s._prune_beyond_length()


class SyncPage(Page):
    def __init__(self, ctrl, mode: str, parent=None):
        super().__init__(ctrl, parent)
        assert mode in ("start", "end")
        self.mode = mode
        self.stage = Stage.START if mode == "start" else Stage.END
        self.channel = f"sync-{mode}"
        self.cur: int | None = None
        self.pos = 0
        self.shown: int | None = None     # frame whose picture is on screen (what Mark records)
        self.playing = False
        self._awaiting: int | None = None
        self.undo_stack: list[dict] = []
        self._own = False
        self._sized = False
        self._icons = ThemedIcons()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        ctrl.frames.frameReady.connect(self._on_frame)
        ctrl.changed.connect(self._on_videos_changed)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 10)
        root.setSpacing(8)
        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(8)
        root.addWidget(split, 1)
        self.split = split

        # -- top: viewer | status column; transport bar; filmstrip ------------
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.view = ImageView(left_pans=True)
        self.view.setMinimumSize(320, 180)
        row.addWidget(self.view, 1)
        side, sl = card(None, margins=12, spacing=6)
        side.setFixedWidth(250)
        head = QHBoxLayout()
        self.angle_lbl = label("", "h1")
        head.addWidget(self.angle_lbl)
        head.addStretch(1)
        self.idx_lbl = label("", "badge")
        head.addWidget(self.idx_lbl)
        sl.addLayout(head)
        self.name_lbl = ElidedLabel("", "muted")
        sl.addWidget(self.name_lbl)
        self.marked_lbl = label("", "small", wrap=True)
        sl.addWidget(self.marked_lbl)
        self.warn_lbl = label("", "warn", wrap=True)
        sl.addWidget(self.warn_lbl)
        sl.addStretch(1)
        self.done_lbl = label("", "ok", wrap=True)
        sl.addWidget(self.done_lbl)
        sl.addWidget(label("←/→ ±1 · Shift ±10 · Space play\nM mark · ⌘/Ctrl+Z undo mark", "small", wrap=True))
        row.addWidget(side)
        tl.addLayout(row, 1)

        bar = QHBoxLayout()
        bar.setSpacing(3)
        self.tbtn: dict[str, QToolButton] = {}
        for name, tip, fn in (
                ("to_start", "First frame (Home)", lambda: self.seek(0)),
                ("jump_back", "Back 10 frames (Shift+←)", lambda: self.step(-10)),
                ("step_back", "Back 1 frame (←)", lambda: self.step(-1)),
                ("play", "Play / pause (Space)", self.toggle_play),
                ("step_fwd", "Forward 1 frame (→)", lambda: self.step(1)),
                ("jump_fwd", "Forward 10 frames (Shift+→)", lambda: self.step(10)),
                ("to_end", "Last frame (End)", lambda: self.seek(10**9))):
            b = QToolButton()
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.setFixedSize(32, 30)
            b.setIconSize(QSize(18, 18))
            self._icons.bind(b, name)
            b.clicked.connect(fn)
            bar.addWidget(b)
            self.tbtn[name] = b
        bar.addSpacing(10)
        self.frame_lbl = label("", "readout")
        self.frame_lbl.setFont(theme.mono_font(14))
        bar.addWidget(self.frame_lbl)
        bar.addStretch(1)
        self.reason_lbl = label("", "warn")
        bar.addWidget(self.reason_lbl)
        what = "first inhalation" if mode == "start" else "last exhalation"
        self.mark_btn = button(f"Mark {what} frame", accent=True, tip="M or Enter")
        self.mark_btn.setFocusPolicy(Qt.NoFocus)
        self.mark_btn.setMinimumWidth(220)
        self.mark_btn.clicked.connect(self.mark)
        bar.addWidget(self.mark_btn)
        tl.addLayout(bar)
        self.timeline = ScrubTimeline()
        self.timeline.scrubbed.connect(self.seek)
        tl.addWidget(self.timeline)
        split.addWidget(top)

        # -- bottom: aligned stack ----------------------------------------------
        bot, bl = card(None, margins=10, spacing=2)
        hdr = QHBoxLayout()
        hdr.addWidget(label("Synced timeline", "h2"))
        self.stack_count = label("", "badge")
        hdr.addWidget(self.stack_count)
        if mode == "end":
            hdr.addSpacing(12)
            hdr.addWidget(label("Slice end:", "small"))
            self.choice = Segmented([("pick", "Pick last exhalation frame per video"),
                                     ("crop", "Crop all to shortest run")])
            self.choice.changed.connect(self._choice_changed)
            hdr.addWidget(self.choice)
        hdr.addSpacing(12)
        self.len_lbl = ElidedLabel("", "muted")
        self.len_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hdr.addWidget(self.len_lbl, 1)
        bl.addLayout(hdr)
        self.stack = TrackStack()
        self.stack.rowClicked.connect(self.load)
        bl.addWidget(self.stack, 1)
        split.addWidget(bot)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._sized and self.split.height() > 200:
            self._sized = True
            n = max(len(self.s.videos), 1)
            want = TrackStack.RULER + 50 + n * 19
            h = self.split.height()
            sb = int(min(max(want, 160), h * 0.33))
            self.split.setSizes([h - sb, sb])

    # -- state helpers ----------------------------------------------------
    def instruction(self) -> str:
        if self.mode == "start":
            return ("Scrub to the first frame of inhalation and press Mark. Marked videos join the synced "
                    "timeline below; click a row to re-pick.")
        if not self.s.use_end_frames:
            return ("Every slice is cropped to the shortest remaining run (shaded below), "
                    "or pick each video's last exhalation frame instead.")
        return ("Scrub to the last frame of exhalation and press Mark. Every slice is cropped to the longest "
                "marked breath (outlined below); shorter ones keep playing past their end.")

    def _next_title(self) -> str:
        return "Segment" if self.s.workflow == "surface" else "Click"

    def picking(self) -> bool:
        return self.mode == "start" or self.s.use_end_frames

    def needs(self, i: int) -> bool:
        v = self.s.videos[i]
        return v.start is None if self.mode == "start" else (self.s.use_end_frames and v.end is None)

    def _next_needing(self, after: int) -> int | None:
        n = len(self.s.videos)
        for d in range(1, n + 1):
            j = (after + d) % n
            if self.needs(j):
                return j
        return None

    def _on_videos_changed(self, tag: str) -> None:
        """Adding/removing re-sorts the list: index-based state (current video, undo snapshots) is stale."""
        if tag in ("videos", "info"):     # indices / frame counts moved: entries no longer apply
            self.undo_stack.clear()
            self.cur = None

    def on_reset(self) -> None:
        self.cur = None
        self.undo_stack.clear()
        self._sized = False
        self.stop()

    def enter(self) -> None:
        n = len(self.s.videos)
        if self.mode == "end":
            self.choice.set_value("pick" if self.s.use_end_frames else "crop")
        if self.cur is None or self.cur >= n or not self.needs(self.cur):
            nxt = self._next_needing(-1)
            self.cur = nxt if nxt is not None else (self.cur if self.cur is not None and self.cur < n else 0)
        self.load(self.cur)

    def leave(self) -> None:
        self.stop()

    def refresh(self, tag: str) -> None:
        if tag in ("videos", "info") and (self.cur is None or self.cur >= len(self.s.videos)):
            self.enter()
            return
        self._update_side()
        self._update_stack()

    # -- navigation -------------------------------------------------------
    def load(self, i: int) -> None:
        if not self.s.videos:
            return
        self.stop()
        self.cur = i
        v = self.s.videos[i]
        src = self.ctrl.source(i)
        n = src.frame_count if src else 0
        mark = v.start if self.mode == "start" else (v.end if self.s.use_end_frames else None)
        if mark is None and self.mode == "end":
            L = self.s.common_length()
            if L and not self.s.use_end_frames:
                mark = v.start + L - 1
            else:   # start near where the other picked slices end, so the short-slice warning stays quiet
                others = [a for j in range(len(self.s.videos)) if j != i and (a := self.s.available_length(j))]
                guess = v.start + int(statistics.median(others)) - 1 if others and self.s.use_end_frames else v.start
                mark = min(guess, n - 1) if n else v.start
        self.pos = mark if mark is not None else 0
        self.timeline.set_video(self.ctrl.thumbs(i), n, src.fps if src else 30.0)
        self.view.caption = f"{self.ctrl.angle_label(i)}  ·  {v.name}"
        self.seek(self.pos, force=True)
        self._update_side()
        self._update_stack()
        self.view.setFocus()

    def seek(self, f: int, force: bool = False) -> None:
        src = self.ctrl.source(self.cur) if self.cur is not None else None
        if src is None:
            self.view.placeholder = "Video not loaded"
            self.view.set_image(None)
            self.shown = None
            self._update_mark_state()
            return
        f = min(max(int(f), 0), src.frame_count - 1)
        if f == self.pos and not force and not self.view.low_res and self.view.full_image() is not None:
            return
        self.pos = f
        self.timeline.set_pos(f)
        self._update_readout()
        path = self.s.videos[self.cur].path
        img = self.ctrl.frames.peek(path, f)
        if img is not None:
            self.view.set_image(img)
            self.shown = f
            self._awaiting = None
        else:
            if not self.playing:  # show the thumbnail now; the sharp frame replaces it when decoded
                th = self.ctrl.thumbs(self.cur)
                if th:
                    self.view.set_image(th[f], QSize(src.width, src.height))
                    self.shown = f
            self._awaiting = f
            self.ctrl.frames.request(self.channel, path, f)
        self._update_mark_state()

    def step(self, d: int) -> None:
        self.stop()
        self.seek(self.pos + d)

    def _on_frame(self, channel: str, path: str, frame: int, img: QImage) -> None:
        if channel != self.channel or self.cur is None or self.cur >= len(self.s.videos):
            return
        if path == self.s.videos[self.cur].path and frame == self.pos:
            self.view.set_image(img)
            self.shown = frame
            self._awaiting = None
            self._update_mark_state()

    # -- playback ---------------------------------------------------------
    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
            return
        src = self.ctrl.source(self.cur) if self.cur is not None else None
        if src is None:
            return
        if self.pos >= src.frame_count - 1:
            self.seek(0)
        self.playing = True
        self._icons.set(self.tbtn["play"], "pause")
        self._timer.start(int(1000 / (src.fps or 30)))

    def stop(self) -> None:
        if self.playing:
            self.playing = False
            self._timer.stop()
            self._icons.set(self.tbtn["play"], "play")
            if self._awaiting is not None and self.shown is not None:
                self.seek(self.shown, force=True)   # land on the picture the user actually saw

    def _tick(self) -> None:
        if self._awaiting is not None:   # frame-paced: never run ahead of the decoder
            return
        src = self.ctrl.source(self.cur)
        if src is None or self.pos >= src.frame_count - 1:
            self.stop()
            return
        self.seek(self.pos + 1)

    # -- marking ----------------------------------------------------------
    def mark_block_reason(self) -> str:
        """Why Mark is disabled right now ('' if it is allowed)."""
        if self.cur is None or not self.picking() or self.ctrl.source(self.cur) is None:
            return "video not loaded" if self.picking() else ""
        v = self.s.videos[self.cur]
        if self.mode == "end" and v.start is not None and (self.shown if self.shown is not None else self.pos) < v.start:
            return f"before this video's start (frame {v.start})"
        return ""

    # -- undo (D13): each entry is the delta of one mark, never a whole-session snapshot -----------
    def _begin_entry(self, i: int | None, field: str) -> dict:
        """Record what the next mutation may change: field of video i, and every video's labels."""
        s = self.s
        before = s.use_end_frames if field == "use_end" else getattr(s.videos[i], field)
        return {"i": i, "field": field, "before": before,
                "clicks_before": [s.marks(j) for j in range(len(s.videos))], "paths": [v.path for v in s.videos],
                "profiles_before": [(dict(v.profiles), set(v.pinned)) for v in s.videos]}

    def _finish_entry(self, e: dict) -> None:
        s = self.s
        i, field = e["i"], e["field"]
        e["after"] = s.use_end_frames if field == "use_end" else getattr(s.videos[i], field)
        e["end_before"] = e.pop("end_before", None)
        # exactly the labels (clicks and hidden marks) this mark discarded, per video
        e["removed"] = {j: {k: m for k, m in cb.items() if not s.is_frame_done(j, k)}
                        for j, cb in enumerate(e.pop("clicks_before"))}
        e["removed"] = {j: r for j, r in e["removed"].items() if r}
        gone = {j: ({k: p for k, p in pb.items() if k not in s.videos[j].profiles}, pins - s.videos[j].pinned)
                for j, (pb, pins) in enumerate(e.pop("profiles_before"))}
        e["profiles_removed"] = {j: g for j, g in gone.items() if g[0]}
        touched = set(e["removed"]) | set(e["profiles_removed"]) | ({i} if i is not None else set())
        # state of the touched videos right after the mark; undo requires it unchanged
        e["after_state"] = {j: (s.videos[j].start, s.videos[j].end, s.marks(j) if j == i else None,
                                dict(s.videos[j].profiles)) for j in touched}
        e["use_end_after"] = s.use_end_frames
        self.undo_stack.append(e)

    def _entry_valid(self, e: dict) -> bool:
        s = self.s
        if e["paths"] != [v.path for v in s.videos] or s.use_end_frames != e["use_end_after"]:
            return False
        for j, (st, en, cl, pr) in e["after_state"].items():
            v = s.videos[j]
            if (v.start, v.end) != (st, en) or (cl is not None and s.marks(j) != cl) or v.profiles != pr:
                return False   # changed since the mark (incl. labels picked against the new frame)
            if any(s.is_frame_done(j, k) for k in e["removed"].get(j, {})):
                return False
        return True

    def mark(self) -> None:
        if not self.picking() or self.mark_block_reason():
            return
        was_playing = self.playing
        f = self.shown if self.shown is not None else self.pos   # B10: what is on screen
        self.stop()
        if was_playing and self.pos != f:
            self.seek(f, force=True)
        i, s = self.cur, self.s
        v = s.videos[i]
        trial = Session.from_dict(s.to_dict())       # decide everything on a dry run first
        surface = s.workflow == "surface"
        clear_end = False
        if self.mode == "start":
            if f == v.start:
                return
            clear_end = s.use_end_frames and v.end is not None and f > v.end
            if clear_end:
                trial.set_end(i, None)
            lost = trial.set_start(i, f)
            old = "unset" if v.start is None else f"frame {v.start}"
            parts = []
            if clear_end:
                parts.append(f"Frame {f} is after this video's end frame ({v.end}); the end frame will be cleared.")
            if lost and surface:
                parts.append(f"{lost_words(s, lost)} will be discarded" + (
                    " (this video's lines were drawn against the old start; its auto-detected lines are dropped "
                    "too and can be detected again)." if v.pinned else "."))
            elif lost:
                parts.append(f"{lost} frame label{'s' if lost != 1 else ''} (clicks or not-visible marks) will be "
                             "discarded" + (" (this video's own labels were picked against the old start)."
                                            if v.clicks or v.hidden else "."))
            if parts and not widgets.confirm(
                    self, "Move start frame?", f"{v.name}: start {old} → frame {f}.\n\n" + "\n".join(parts),
                    f"Move start{' and discard ' + lost_words(s, lost, short=True) if lost else ''}",
                    "Keep current start"):
                return
        else:
            if f == v.end:
                return
            lost = trial.set_end(i, f)
            old = "unset" if v.end is None else f"frame {v.end}"
            if lost and not widgets.confirm(
                    self, "Move end frame?",
                    f"{v.name}: end {old} → frame {f}.\n\nThe common length shrinks, so "
                    f"{lost_words(s, lost, labels=True)} beyond it will be discarded.",
                    f"Move end and discard {lost_words(s, lost, short=True)}", "Keep current end"):
                return
        e = self._begin_entry(i, "start" if self.mode == "start" else "end")
        if self.mode == "start":
            e["end_before"] = v.end
            if clear_end:
                s.set_end(i, None)
            s.set_start(i, f)
            self._finish_entry(e)
            self._commit("start")
        else:
            s.set_end(i, f)
            self._finish_entry(e)
            self._commit("end")
        dropped = sum(len(g[0]) for g in e["profiles_removed"].values())
        if dropped:                                  # surface: auto-detected lines go without a prompt
            self.ctrl.message.emit(f"{dropped} skin line{'s' if dropped != 1 else ''} of the old frames dropped "
                                   "(⌘/Ctrl+Z brings them back, or detect again on Segment)")
        nxt = self._next_needing(i)
        if nxt is not None:
            self.load(nxt)
        else:
            self._update_side()
            self._update_stack()

    def undo(self) -> None:
        if not self.undo_stack:
            self.ctrl.message.emit("Nothing to undo")
            return
        e = self.undo_stack.pop()
        if not self._entry_valid(e):
            self.undo_stack.clear()
            self.ctrl.message.emit("Can't undo: that video's frames or "
                                   f"{'skin lines' if self.s.workflow == 'surface' else 'clicks'} changed since the mark")
            return
        trial = Session.from_dict(self.s.to_dict())
        if _apply_undo(trial, e):
            # restoring would shrink L below clicks placed after the mark: never delete those
            self.undo_stack.clear()
            self.ctrl.message.emit(f"Can't undo: {'skin lines edited' if self.s.workflow == 'surface' else 'clicks placed'}"
                                   " since the mark would be lost")
            return
        s, i = self.s, e["i"]
        _apply_undo(s, e)
        self._commit("length" if e["field"] == "use_end" else e["field"])
        if e["field"] == "use_end":
            self.ctrl.changed.emit("instruction")
            self.cur = None
            self.enter()
        else:
            self.ctrl.message.emit(f"Undid mark on {s.videos[i].name}")
            self.load(i)

    def _commit(self, tag: str) -> None:
        self._own = True
        try:
            self.ctrl.commit(tag)
        finally:
            self._own = False

    def _choice_changed(self, key: str) -> None:
        use = key == "pick"
        if use == self.s.use_end_frames:
            return
        lost = self.s.clicks_cleared_by_length(use_end_frames=use)
        if lost and not widgets.confirm(
                self, "Change how slices end?",
                f"Switching to '{'pick end frames' if use else 'crop to shortest'}' shortens the common length, "
                f"so {lost_words(self.s, lost, labels=True).replace(' (clicks or not-visible marks)', '')} beyond it "
                "will be discarded.",
                f"Switch and discard {lost_words(self.s, lost, short=True)}", "Keep current choice"):
            self.choice.set_value("pick" if self.s.use_end_frames else "crop")
            return
        e = self._begin_entry(None, "use_end")
        self.s.set_use_end_frames(use)
        self._finish_entry(e)
        self._commit("length")
        self.ctrl.changed.emit("instruction")
        self.cur = None
        self.enter()

    def shortcut(self, name: str) -> bool:
        acts = {"left": lambda: self.step(-1), "right": lambda: self.step(1),
                "shift_left": lambda: self.step(-10), "shift_right": lambda: self.step(10),
                "space": self.toggle_play, "home": lambda: self.seek(0), "end": lambda: self.seek(10**9),
                "mark": self.mark, "undo": self.undo}
        if name in acts:
            acts[name]()
            return True
        return False

    # -- views ------------------------------------------------------------
    def _markers(self, i: int):
        v = self.s.videos[i]
        n = self.s.data_length(i)
        end = v.end if self.s.use_end_frames else None
        used = (v.start, v.start + n - 1) if n else None      # clipped where the file ends inside the crop
        return v.start, end, used

    def _update_readout(self) -> None:
        src = self.ctrl.source(self.cur) if self.cur is not None else None
        if src is None:
            self.frame_lbl.setText("")
            return
        self.frame_lbl.setText(f"Frame {self.pos:>3}/{src.frame_count - 1} · {self.pos / src.fps:5.2f} s")

    def _update_mark_state(self) -> None:
        r = self.mark_block_reason()
        self.mark_btn.setEnabled(not r and self.picking())
        self.reason_lbl.setText(f"Can't mark: {r}" if r and self.picking() else "")
        self.warn_lbl.setText(self._short_warning())

    def _short_warning(self) -> str:
        """D2: the slice ending at the playhead would be much shorter than the other picked slices."""
        s = self.s
        if self.mode != "end" or not s.use_end_frames or self.cur is None:
            return ""
        v = s.videos[self.cur]
        if v.start is None:
            return ""
        cand = self.pos - v.start + 1
        others = [s.available_length(j) for j in range(len(s.videos)) if j != self.cur]
        others = [n for n in others if n]
        if not others or cand <= 0:
            return ""
        med = statistics.median(others)
        if cand < SHORT_FRACTION * med:
            return (f"Ending here gives {cand} frames (others ~{med:g}). Is this the last exhalation? "
                    "(This video would then play past its end to the longest breath.)")
        if cand * SHORT_FRACTION > med:
            return (f"Ending here gives {cand} frames (others ~{med:g}); every slice would be extended to "
                    f"{cand} (the longest marked breath).")
        return ""

    def _update_side(self) -> None:
        s = self.s
        if self.cur is None or self.cur >= len(s.videos):
            return
        i = self.cur
        v = s.videos[i]
        self.angle_lbl.setText(self.ctrl.angle_label(i))
        self.name_lbl.set_text(v.name, v.path)
        self.idx_lbl.setText(f"Video {i + 1} of {len(s.videos)}")
        self._update_readout()
        pick = self.picking()
        self.mark_btn.setVisible(pick)
        for b in self.tbtn.values():
            b.setEnabled(self.ctrl.source(i) is not None)
        if self.mode == "start":
            self.marked_lbl.setText(f"Marked start: frame {v.start}" if v.start is not None else "Not marked yet")
            left = sum(x.start is None for x in s.videos)
            self.done_lbl.setText("" if left else "All start frames marked. Continue to End of slice →")
        elif pick:
            self.marked_lbl.setText(f"Start frame {v.start} · " +
                                    (f"marked end: frame {v.end}" if v.end is not None else "end not marked yet"))
            left = sum(x.end is None for x in s.videos)
            L = s.common_length()
            self.done_lbl.setText("" if left else f"All end frames marked (L = {L} frames, the longest breath). "
                                                  f"Continue to {self._next_title()} →")
        else:
            L = s.common_length()
            self.marked_lbl.setText(f"Start frame {v.start} · kept frames {v.start}–{v.start + L - 1}" if L else "")
            self.done_lbl.setText(f"Ready. Continue to {self._next_title()} →" if L else "")
        self.timeline.set_markers(*self._markers(i))
        self._update_mark_state()

    def _update_stack(self) -> None:
        s = self.s
        n = len(s.videos)
        rows = []
        lim = s.limiting_videos()
        for i, v in enumerate(s.videos):
            if v.start is None or self.ctrl.source(i) is None:
                continue
            rows.append(StackRow(index=i, label=self.ctrl.angle_label(i), name=v.name, thumbs=self.ctrl.thumbs(i),
                                 n=self.ctrl.source(i).frame_count, start=v.start, end=v.end,
                                 current=i == self.cur, limiting=i in lim))
        left = [i for i in range(n) if s.videos[i].start is None]
        pend = ""
        if left:
            pend = (f"{len(left)} more to mark · now showing {self.ctrl.angle_label(self.cur)}" if self.cur in left
                    else f"{len(left)} more to mark")
        fps = next((self.ctrl.source(r.index).fps for r in rows), 30.0)
        self.stack.set_rows(rows, n, s.common_length(), fps, pend, show_ends=s.use_end_frames,
                            limit_word="longest" if s.use_end_frames else "limiting")
        self.stack_count.setText(f"{len(rows)} of {n} marked" if self.mode == "start"
                                 else (f"{sum(v.end is not None for v in s.videos)} of {n} ends marked"
                                       if s.use_end_frames else f"{n} videos"))
        self.len_lbl.setText(self.length_text())

    def length_text(self) -> str:
        s = self.s
        fpsm = next((v.fps for v in s.videos if v.fps), 30.0)
        L = s.common_length()
        if L:
            names = ", ".join(self.ctrl.angle_label(j) for j in s.limiting_videos())
            if not s.use_end_frames:
                return f"Common length L = {L} frames ({L / fpsm:.2f} s) · limited by {names}"
            short = [self.ctrl.angle_label(i) for i in range(len(s.videos)) if (s.data_length(i) or 0) < L]
            return (f"Common length L = {L} frames ({L / fpsm:.2f} s) · longest breath: {names}"
                    + (f" · file ends early (no data after): {', '.join(short)}" if short else ""))
        known = [(s.available_length(i), i) for i in range(len(s.videos))]
        known = [(n, i) for n, i in known if n]
        if known and self.mode == "end" and s.use_end_frames:
            m = max(n for n, _ in known)
            names = ", ".join(self.ctrl.angle_label(i) for n, i in known if n == m)
            return (f"Provisional L = {m} frames ({m / fpsm:.2f} s) from {len(known)} of {len(s.videos)} ends "
                    f"· longest breath: {names}")
        return ""
