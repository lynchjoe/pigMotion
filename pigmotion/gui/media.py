"""Off-GUI-thread video opening and frame decoding.

VideoPool opens VideoSources on a thread pool (~0.5 s each) keyed by path.
FrameService decodes on one worker thread; each channel keeps only its latest
request, so fast scrubbing never queues stale decodes. Prefetch requests run
only when no channel is waiting.
"""
from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from ..video import VideoSource

__all__ = ["rgb_to_qimage", "VideoPool", "FrameService"]


def rgb_to_qimage(a: np.ndarray) -> QImage:
    """Deep copy (the array is shared with the frame cache and read-only)."""
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, a.strides[0], QImage.Format_RGB888).copy()


class _Entry:
    __slots__ = ("state", "source", "thumbs", "error")

    def __init__(self):
        self.state = "loading"   # loading | ready | missing | error
        self.source: VideoSource | None = None
        self.thumbs: list[QImage] = []
        self.error = ""


class VideoPool(QObject):
    """Open VideoSources for the session's paths. Signals carry the path."""
    ready = Signal(str)
    failed = Signal(str, str)
    _done = Signal(str, int, object, object, str)   # path, generation, source, thumbs, error (worker -> GUI)

    def __init__(self, parent=None, workers: int = 3):
        super().__init__(parent)
        self._exec = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="open")
        self._entries: dict[str, _Entry] = {}
        self._gen: dict[str, int] = {}
        self._done.connect(self._on_done)

    def sync(self, paths: list[str]) -> None:
        """Open new paths, close ones no longer listed; already-open sources are kept."""
        for p in [p for p in self._entries if p not in paths]:
            self._close(p)
        for p in paths:
            if p not in self._entries:
                self._open(p)

    def reopen(self, path: str) -> None:
        self._close(path)
        self._open(path)

    def entry(self, path: str) -> _Entry | None:
        return self._entries.get(path)

    def source(self, path: str) -> VideoSource | None:
        e = self._entries.get(path)
        return e.source if e and e.state == "ready" else None

    def state(self, path: str) -> str:
        e = self._entries.get(path)
        return e.state if e else "missing"

    def thumbs(self, path: str) -> list[QImage]:
        e = self._entries.get(path)
        return e.thumbs if e else []

    def all_ready(self, paths: list[str]) -> bool:
        return bool(paths) and all(self.state(p) == "ready" for p in paths)

    def busy(self) -> bool:
        return any(e.state == "loading" for e in self._entries.values())

    def shutdown(self) -> None:
        self._exec.shutdown(wait=True, cancel_futures=True)   # no open job may outlive the app
        for p in list(self._entries):
            self._close(p)

    # -- internals --------------------------------------------------------
    def _open(self, path: str) -> None:
        self._entries[path] = _Entry()
        gen = self._gen[path] = self._gen.get(path, 0) + 1

        def job():
            try:
                src = VideoSource(path)
                thumbs = [rgb_to_qimage(src.thumbnail(i)) for i in range(src.frame_count)]
                self._done.emit(path, gen, src, thumbs, "")
            except FileNotFoundError:
                self._done.emit(path, gen, None, None, "missing")
            except Exception as e:  # noqa: BLE001 - report any decode failure in the UI
                self._done.emit(path, gen, None, None, f"{type(e).__name__}: {e}")

        self._exec.submit(job)

    def _close(self, path: str) -> None:
        e = self._entries.pop(path, None)
        self._gen[path] = self._gen.get(path, 0) + 1
        if e and e.source:
            e.source.close()

    def _on_done(self, path, gen, src, thumbs, err) -> None:
        e = self._entries.get(path)
        if e is None or self._gen.get(path) != gen:
            if src:
                src.close()
            return
        if src is not None:
            e.state, e.source, e.thumbs = "ready", src, thumbs
            self.ready.emit(path)
        else:
            e.state = "missing" if err == "missing" else "error"
            e.error = "file not found" if err == "missing" else err
            self.failed.emit(path, e.error)


class FrameService(QObject):
    """frameReady(channel, path, frame, QImage) is emitted in the GUI thread."""
    frameReady = Signal(str, str, int, QImage)

    def __init__(self, pool: VideoPool, parent=None):
        super().__init__(parent)
        self.pool = pool
        self._cv = threading.Condition()
        self._pending: dict[str, tuple[str, int]] = {}
        self._prefetch: deque[tuple[str, int]] = deque()
        self._stop = False
        self._t = threading.Thread(target=self._run, name="frames", daemon=True)
        self._t.start()

    def peek(self, path: str, frame: int) -> QImage | None:
        """Full frame if it is already cached (no decode)."""
        src = self.pool.source(path)
        if src is None or not 0 <= frame < src.frame_count:
            return None
        a = src.peek_frame(frame)
        return None if a is None else rgb_to_qimage(a)

    def request(self, channel: str, path: str, frame: int) -> None:
        with self._cv:
            self._pending[channel] = (path, int(frame))
            self._cv.notify()

    def prefetch(self, path: str, frames: list[int]) -> None:
        with self._cv:
            self._prefetch.clear()
            self._prefetch.extend((path, int(f)) for f in frames)
            self._cv.notify()

    def idle(self) -> bool:
        with self._cv:
            return not self._pending and not self._busy

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._cv:
            self._stop = True
            self._pending.clear()
            self._prefetch.clear()
            self._cv.notify()
        self._t.join(timeout)

    _busy = False

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and not self._pending and not self._prefetch:
                    self._cv.wait()
                if self._stop:
                    return
                if self._pending:
                    channel, (path, frame) = self._pending.popitem()
                else:
                    channel, (path, frame) = "", self._prefetch.popleft()
                self._busy = True
            try:
                src = self.pool.source(path)
                if src is None or not 0 <= frame < src.frame_count:
                    continue
                arr = src.get_frame(frame)
                if channel:
                    self.frameReady.emit(channel, path, frame, rgb_to_qimage(arr))
            except Exception:  # noqa: BLE001 - source closed mid-decode, etc.
                pass
            finally:
                with self._cv:
                    self._busy = False
