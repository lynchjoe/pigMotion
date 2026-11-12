"""Frame-accurate random access to a video file via OpenCV.

Strategy (measured on angular_videos/*.mp4: H.264 Main, no B-frames, only ~2
keyframes per file, so a seek decodes up to ~160 frames):
- On open, one sequential decode pass counts the frames that actually decode
  and stores a small RGB thumbnail per frame. Thumbnails serve the timeline
  strip and double as fingerprints for checking seeks.
- get_frame(i): LRU cache hit -> return. If i is a short way ahead of the
  reader, decode forward (grab() skips colour conversion). Otherwise seek with
  CAP_PROP_POS_FRAMES to i - backfill and decode forward, caching the backfill
  frames so stepping backwards is mostly cache hits.
- Every seek is checked against the scan fingerprint. On a mismatch the source
  stops trusting seeks and reopens + decodes from frame 0 instead (slow but exact).
"""
from __future__ import annotations

import itertools
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

__all__ = ["FrameCache", "VideoSource", "DEFAULT_CACHE"]


class FrameCache:
    """Thread-safe LRU cache of frames, bounded in bytes, shareable across sources."""

    def __init__(self, max_bytes: int = 512 * 1024**2):
        self.max_bytes = int(max_bytes)
        self._d: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[int, int]) -> np.ndarray | None:
        with self._lock:
            a = self._d.get(key)
            if a is not None:
                self._d.move_to_end(key)
            return a

    def put(self, key: tuple[int, int], arr: np.ndarray) -> None:
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old.nbytes
            self._d[key] = arr
            self._bytes += arr.nbytes
            while self._bytes > self.max_bytes and len(self._d) > 1:
                _, ev = self._d.popitem(last=False)
                self._bytes -= ev.nbytes

    def evict_source(self, source_id: int) -> None:
        with self._lock:
            for k in [k for k in self._d if k[0] == source_id]:
                self._bytes -= self._d.pop(k).nbytes

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0

    @property
    def nbytes(self) -> int:
        return self._bytes


DEFAULT_CACHE = FrameCache()
_ids = itertools.count()


class VideoSource:
    """Exact random-access frame reader. Frames are RGB uint8 (H, W, 3), read-only.

    Construction decodes the whole file once (~0.3-0.5 s for a 290-frame
    1440x1080 clip); run it off the GUI thread. Methods are thread-safe
    (serialised by an internal lock).
    """

    def __init__(
        self,
        path: str | Path,
        cache: FrameCache | None = None,
        thumb_height: int = 72,
        forward_window: int = 48,
        backfill: int = 8,
    ):
        self.path = Path(path)
        self.cache = cache if cache is not None else DEFAULT_CACHE
        self.forward_window = forward_window
        self.backfill = backfill
        self._id = next(_ids)
        self._lock = threading.RLock()
        self.seek_reliable = True
        self.stats = {"hits": 0, "seeks": 0, "seq_frames": 0, "seek_failures": 0}

        self._cap = self._open()
        self.fps: float = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.reported_frame_count: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._thumbs = self._scan(thumb_height)
        self.frame_count: int = len(self._thumbs)
        if self.frame_count == 0:
            raise IOError(f"no decodable frames in {self.path}")
        self.thumb_height = thumb_height
        self._pos = self.frame_count  # index of the next frame cap.read() returns

    # -- public -----------------------------------------------------------
    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def frame_count_mismatch(self) -> bool:
        """Container metadata disagrees with the decodable frame count (frame_count wins)."""
        return self.reported_frame_count != self.frame_count

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps

    def get_frame(self, i: int) -> np.ndarray:
        i = self._check(i)
        hit = self.cache.get((self._id, i))
        if hit is not None:
            self.stats["hits"] += 1
            return hit
        with self._lock:
            hit = self.cache.get((self._id, i))
            if hit is not None:
                return hit
            return self._decode_to(i)

    def peek_frame(self, i: int) -> np.ndarray | None:
        """Frame i if already cached, else None. Never decodes or blocks on the decode lock."""
        return self.cache.get((self._id, self._check(i)))

    def thumbnail(self, i: int) -> np.ndarray:
        """Stored scan thumbnail (thumb_height tall) of frame i."""
        return self._thumbs[self._check(i)]

    def thumbnails(self, n: int, height: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """n evenly spaced thumbnails -> (frame indices (n,), images (n, h, w, 3)).

        Resized from the scan thumbnails, so no decoding; heights above
        thumb_height are upscaled (blurry) - use get_frame for sharp ones.
        """
        n = max(1, min(int(n), self.frame_count))
        idx = np.round(np.linspace(0, self.frame_count - 1, n)).astype(int)
        imgs = [self._thumbs[j] for j in idx]
        if height is not None and height != self.thumb_height:
            w = max(1, round(self._width * height / self._height))
            interp = cv2.INTER_AREA if height < self.thumb_height else cv2.INTER_LINEAR
            imgs = [cv2.resize(t, (w, height), interpolation=interp) for t in imgs]
        return idx, np.stack(imgs)

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self.cache.evict_source(self._id)

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"VideoSource({str(self.path)!r}, frames={self.frame_count}, {self._width}x{self._height}@{self.fps:g})"

    # -- internals --------------------------------------------------------
    def _open(self) -> cv2.VideoCapture:
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise IOError(f"cannot open video {self.path}")
        return cap

    def _check(self, i: int) -> int:
        i = int(i)
        if not 0 <= i < self.frame_count:
            raise IndexError(f"frame {i} out of range [0, {self.frame_count})")
        return i

    def _thumb_of(self, bgr: np.ndarray) -> np.ndarray:
        t = cv2.resize(bgr, (self._tw, self._th), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(t, cv2.COLOR_BGR2RGB)

    def _scan(self, thumb_height: int) -> list[np.ndarray]:
        thumbs = []
        ok, f = self._cap.read()
        if not ok:
            return thumbs
        self._height, self._width = f.shape[:2]
        self._th = thumb_height
        self._tw = max(1, round(self._width * thumb_height / self._height))
        while ok:
            t = self._thumb_of(f)
            t.flags.writeable = False
            thumbs.append(t)
            ok, f = self._cap.read()
        return thumbs

    def _matches(self, bgr: np.ndarray, i: int) -> bool:
        # Exact decode is deterministic; tolerance covers non-IDR keyframes. Must
        # also beat neighbours, since consecutive frames can look alike.
        t = self._thumb_of(bgr).astype(np.int16)
        mad = lambda j: float(np.abs(t - self._thumbs[j]).mean())
        m = mad(i)
        nb = [mad(j) for j in (i - 1, i + 1) if 0 <= j < self.frame_count]
        return m <= 0.5 and all(m < x for x in nb)

    def _store(self, i: int, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self.cache.put((self._id, i), rgb)
        return rgb

    def _reset_to_start(self) -> None:
        self._cap.release()
        self._cap = self._open()
        self._pos = 0

    def _decode_to(self, i: int) -> np.ndarray:
        if self._cap is None:
            raise IOError("VideoSource is closed")
        lo = max(0, i - self.backfill)
        if not (0 <= i - self._pos <= self.forward_window):
            target = lo
            if self.seek_reliable:
                self.stats["seeks"] += 1
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self._pos = target
                ok, f = self._cap.read()
                if ok and self._matches(f, target):
                    self._pos += 1
                    out = self._store(target, f)
                    if target == i:
                        return out
                else:
                    self.stats["seek_failures"] += 1
                    self.seek_reliable = False
                    self._reset_to_start()
            else:
                self._reset_to_start()
        out = None
        while self._pos <= i:
            self.stats["seq_frames"] += 1
            if self._pos < lo:
                ok = self._cap.grab()
                f = None
            else:
                ok, f = self._cap.read()
            if not ok:
                raise IOError(f"decode failed at frame {self._pos} of {self.path}")
            if f is not None:
                out = self._store(self._pos, f)
            self._pos += 1
        return out
