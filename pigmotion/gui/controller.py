"""Owns the Session, autosaves after every change, and opens its videos."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Signal

from ..session import Session, Stage
from .media import FrameService, VideoPool

__all__ = ["SessionController", "STAGES", "STAGE_TITLES"]

STAGES = list(Stage)
STAGE_TITLES = {
    Stage.IMPORT: "Import", Stage.START: "Sync start", Stage.END: "End of slice", Stage.CLICK: "Click",
    Stage.ORIENT: "Orientation", Stage.SCALE: "Scale", Stage.WIDTH: "Width",
    Stage.EXPORT: "Results",
}


def autosave_dir() -> Path:
    d = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


class SessionController(QObject):
    """changed(tag): tag in {videos, angles, info, start, end, length, clicks, stride, orient, scale, width,
    fusion, stage}."""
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
        self.pool.ready.connect(self._on_ready)
        self.pool.failed.connect(lambda p, e: self._emit_state(p))

    # -- lifecycle --------------------------------------------------------
    def new_session(self, paths: list[str] | None = None, spacing_deg: float | None = None,
                    path: str | Path | None = None) -> None:
        self.session = Session.from_paths(paths, spacing_deg) if paths else Session()
        self.path = Path(path) if path else autosave_dir() / f"untitled-{_dt.datetime.now():%Y%m%d-%H%M%S}.session.json"
        self._after_reset()

    def open(self, path: str | Path) -> None:
        """Raises OSError / ValueError / KeyError for unreadable sessions."""
        self.session = Session.load(path)
        self.path = Path(path)
        self._after_reset()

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
        self.save()
        self.reset.emit()

    def save(self, force: bool = False) -> bool:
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

    def shutdown(self) -> None:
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
        src = self.pool.source(path)
        v = self.session.videos[i]
        if v.frame_count != src.frame_count or v.fps != src.fps:
            removed = self.session.set_video_info(i, src.frame_count, src.fps)
            if removed:
                self.message.emit(f"{v.name}: frame count changed; {removed} clicks beyond the new length removed")
            if v.start is not None and v.start >= src.frame_count:
                self.session.set_start(i, None)
            self.save()
            self.changed.emit("info")
        self.videoState.emit(i)

    # -- stage gating -----------------------------------------------------
    def stage_status(self) -> dict[Stage, tuple[bool, bool, str]]:
        """stage -> (reachable, done, reason if unreachable)."""
        s = self.session
        n = len(s.videos)
        ready = self.all_ready()
        starts = n > 0 and all(v.start is not None for v in s.videos)
        L = s.common_length()
        st = {}
        st[Stage.IMPORT] = (True, ready, "")
        st[Stage.START] = (ready, starts, "add videos and wait for them to load" if not ready else "")
        st[Stage.END] = (ready and starts, L is not None, "mark every start frame first")
        st[Stage.CLICK] = (ready and L is not None, n > 0 and len(s.complete_videos()) == n,
                           "finish the start/end frames first")
        st[Stage.ORIENT] = (ready, s.x_positive is not None, "add videos first")
        st[Stage.SCALE] = (ready, s.scale.mm_per_px is not None, "add videos first")
        st[Stage.WIDTH] = (ready and starts, n > 0 and len(s.measured_widths()) == n, "mark every start frame first")
        st[Stage.EXPORT] = (ready and L is not None, False, "finish the start/end frames first")
        return st
