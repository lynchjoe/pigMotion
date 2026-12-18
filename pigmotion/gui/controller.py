"""Owns the Session, autosaves after every change, and opens its videos."""
from __future__ import annotations

import dataclasses
import datetime as _dt
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, QTimer, Signal

from ..session import Session, Stage
from .media import FrameService, VideoPool

__all__ = ["SessionController", "STAGES", "SURFACE_STAGES", "STAGE_TITLES", "WORKFLOW_TITLES", "stages_for",
           "anytime_stages", "snapshot", "lost_words"]

STAGES = [Stage.IMPORT, Stage.START, Stage.END, Stage.CLICK, Stage.ORIENT, Stage.SCALE, Stage.WIDTH,
          Stage.EXPORT]   # motion workflow
SURFACE_STAGES = [Stage.IMPORT, Stage.START, Stage.END, Stage.SEGMENT, Stage.ORIGIN, Stage.ORIENT, Stage.SCALE,
                  Stage.VOLUME]
STAGE_TITLES = {
    Stage.IMPORT: "Import", Stage.START: "Sync start", Stage.END: "End of slice", Stage.CLICK: "Click",
    Stage.ORIENT: "Orientation", Stage.SCALE: "Scale", Stage.WIDTH: "Width",
    Stage.EXPORT: "Results", Stage.SEGMENT: "Segment", Stage.ORIGIN: "Origin", Stage.VOLUME: "Volume",
}
WORKFLOW_TITLES = {"motion": "Motion", "surface": "Surface"}
SAVE_INTERVAL_MS = 1000   # touch(): a session with every skin line is ~1.6 MB / ~55 ms per save


def stages_for(workflow: str) -> list[Stage]:
    return SURFACE_STAGES if workflow == "surface" else STAGES


def anytime_stages(workflow: str) -> tuple[Stage, ...]:
    """Steps the stepper draws as "can be done any time" (needed before export, not in sequence)."""
    return (Stage.ORIGIN, Stage.ORIENT, Stage.SCALE) if workflow == "surface" else \
        (Stage.ORIENT, Stage.SCALE, Stage.WIDTH)


def lost_words(session: Session, n: int, labels: bool = False, short: bool = False) -> str:
    """What the session's "removed" counts count, for confirmation texts: "3 clicks" / "1 hand-edited skin line".
    labels=True: the motion wording where not-visible marks are included. short=True: for a button
    ("1 line" / "3 labels")."""
    if short:
        noun = "line" if session.workflow == "surface" else "label"
        return f"{n} {noun}{'s' if n != 1 else ''}"
    if session.workflow == "surface":
        return f"{n} hand-edited skin line{'s' if n != 1 else ''}"
    if labels:
        return f"{n} frame label{'s' if n != 1 else ''} (clicks or not-visible marks)"
    return f"{n} click{'s' if n != 1 else ''}"


def snapshot(session: Session) -> Session:
    """Copy that a worker thread may read while the GUI keeps editing: containers are copied, their values
    shared (the session replaces a profile's point list, never mutates it)."""
    vids = [dataclasses.replace(v, clicks=dict(v.clicks), hidden=set(v.hidden), profiles=dict(v.profiles),
                                pinned=set(v.pinned)) for v in session.videos]
    return dataclasses.replace(session, videos=vids, scale=dataclasses.replace(session.scale),
                               volume=dataclasses.replace(session.volume), skin=dataclasses.replace(session.skin))


def autosave_dir() -> Path:
    d = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


class SessionController(QObject):
    """changed(tag): tag in {videos, angles, info, start, end, length, clicks, stride, orient, scale, width,
    fusion, stage, profiles, origin, volume, skin}."""
    changed = Signal(str)
    reset = Signal()             # a different Session object was loaded
    videoState = Signal(int)     # a video finished opening (or failed)
    message = Signal(str)        # transient status-bar text
    saveError = Signal(str)
    saved = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = VideoPool(self)
        self.frames = FrameService(self.pool, self)
        self.session = Session()
        self.path: Path | None = None
        self.last_save_ok = True
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_INTERVAL_MS)
        self._save_timer.timeout.connect(self.save)
        self.pool.ready.connect(self._on_ready)
        self.pool.failed.connect(lambda p, e: self._emit_state(p))

    # -- lifecycle --------------------------------------------------------
    def new_session(self, paths: list[str] | None = None, spacing_deg: float | None = None,
                    path: str | Path | None = None, workflow: str = "motion") -> None:
        self.flush()
        self.session = Session.from_paths(paths, spacing_deg) if paths else Session()
        self.session.workflow = workflow
        self.session.perp_labelled = False      # the Orientation page asks; Session.orientation_complete
        self.path = Path(path) if path else autosave_dir() / f"untitled-{_dt.datetime.now():%Y%m%d-%H%M%S}.session.json"
        self._after_reset()

    def open(self, path: str | Path) -> None:
        """Raises OSError / ValueError / KeyError for unreadable sessions."""
        self.flush()                      # first: `path` may be the open session's own file
        new = Session.load(path)
        self.session = new
        self.path = Path(path)
        self._after_reset()

    @property
    def workflow(self) -> str:
        return self.session.workflow

    def stages(self) -> list[Stage]:
        """The current workflow's steps, in order."""
        return stages_for(self.session.workflow)

    def save_as(self, path: str | Path) -> bool:
        """Switch the autosave target only if writing there succeeds (B9)."""
        old = self.path
        self.path = Path(path)
        if self.save(force=True):
            return True
        self.path = old
        return False

    def _after_reset(self) -> None:
        self.pool.sync(self.paths())
        for i, v in enumerate(self.session.videos):   # a source kept open from the last session sends no `ready`
            src = self.pool.source(v.path)
            if src is not None:
                self._take_info(i, src)
        self.save()
        self.reset.emit()

    def _take_info(self, i: int, src) -> bool:
        """Frame count and fps of an open source into the session; True if they changed."""
        v = self.session.videos[i]
        if v.frame_count == src.frame_count and v.fps == src.fps:
            return False
        removed = self.session.set_video_info(i, src.frame_count, src.fps)
        if removed:
            self.message.emit(f"{v.name}: frame count changed; {lost_words(self.session, removed)} beyond "
                              "the new length removed")
        if v.start is not None and v.start >= src.frame_count:
            self.session.set_start(i, None)
        return True

    def save(self, force: bool = False) -> bool:
        self._save_timer.stop()
        if self.path is None or (not force and not self.session.videos and not self.path.exists()):
            return False  # don't litter empty untitled sessions
        try:
            self.session.save(self.path)
            self.last_save_ok = True
            self.saved.emit(str(self.path))
            return True
        except OSError as e:
            self.last_save_ok = False
            self.saveError.emit(f"Autosave failed: {e}")
            return False

    def commit(self, tag: str) -> None:
        """Call after mutating self.session."""
        if tag == "videos":
            self.pool.sync(self.paths())
        self.save()
        self.changed.emit(tag)

    def touch(self, tag: str) -> None:
        """commit() with the save deferred and coalesced to one per SAVE_INTERVAL_MS (hand edits of skin
        lines, volume settings)."""
        if tag == "videos":
            self.pool.sync(self.paths())
        if not self._save_timer.isActive():
            self._save_timer.start()
        self.changed.emit(tag)

    def flush(self) -> None:
        """Write a save that touch() deferred."""
        if self._save_timer.isActive():
            self.save()

    def shutdown(self) -> None:
        self._save_timer.stop()
        self.frames.shutdown()
        self.pool.shutdown()

    # -- helpers ----------------------------------------------------------
    def paths(self) -> list[str]:
        return [v.path for v in self.session.videos]

    def source(self, i: int):
        return self.pool.source(self.session.videos[i].path)

    def thumbs(self, i: int):
        return self.pool.thumbs(self.session.videos[i].path)

    def state(self, i: int) -> str:
        return self.pool.state(self.session.videos[i].path)

    def all_ready(self) -> bool:
        return self.pool.all_ready(self.paths())

    def relocate(self, i: int, new_path: str) -> None:
        self.session.videos[i].path = str(Path(new_path).resolve())
        self.commit("videos")

    def angle_label(self, i: int) -> str:
        return f"{self.session.videos[i].angle_deg:g}°"

    def _index(self, path: str) -> int | None:
        for i, v in enumerate(self.session.videos):
            if v.path == path:
                return i
        return None

    def _emit_state(self, path: str) -> None:
        i = self._index(path)
        if i is not None:
            self.videoState.emit(i)

    def _on_ready(self, path: str) -> None:
        i = self._index(path)
        if i is None:
            return
        if self._take_info(i, self.pool.source(path)):
            self.save()
            self.changed.emit("info")
        self.videoState.emit(i)

    # -- stage gating -----------------------------------------------------
    def stage_status(self) -> dict[Stage, tuple[bool, bool, str]]:
        """stage -> (reachable, done, reason if unreachable), for the current workflow's stages."""
        s = self.session
        n = len(s.videos)
        ready = self.all_ready()
        starts = n > 0 and all(v.start is not None for v in s.videos)
        L = s.common_length()
        st = {}
        st[Stage.IMPORT] = (True, ready, "")
        st[Stage.START] = (ready, starts, "add videos and wait for them to load" if not ready else "")
        st[Stage.END] = (ready and starts, L is not None, "mark every start frame first")
        if s.workflow == "surface":
            st[Stage.SEGMENT] = (ready and L is not None, n > 0 and len(s.segmented_videos()) == n,
                                 "finish the start/end frames first")
            st[Stage.ORIGIN] = (ready, s.origin is not None, "add videos first")
            st[Stage.ORIENT] = (ready, s.orientation_complete(), "add videos first")
            st[Stage.SCALE] = (ready, s.scale.mm_per_px is not None, "add videos first")
            st[Stage.VOLUME] = (ready and L is not None, False, "finish the start/end frames first")
            return st
        st[Stage.CLICK] = (ready and L is not None, n > 0 and len(s.complete_videos()) == n,
                           "finish the start/end frames first")
        st[Stage.ORIENT] = (ready, s.orientation_complete(), "add videos first")
        st[Stage.SCALE] = (ready, s.scale.mm_per_px is not None, "add videos first")
        st[Stage.WIDTH] = (ready and starts, n > 0 and len(s.measured_widths()) == n, "mark every start frame first")
        st[Stage.EXPORT] = (ready and L is not None, False, "finish the start/end frames first")
        return st
