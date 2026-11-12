"""Session state for the pigMotion workflow, with JSON persistence.

A frame k of a video carries at most one label: a click (x, y) or a "hidden" mark (feature not
visible). Labels are keyed by slice index k; video frame = start + k. Invalidation rules apply to
both kinds alike:
- Changing a video's start frame clears that video's labels (k -> frame mapping moved).
- Anything that shortens the common length L, or the frames a video's file still has
  (data_length), drops labels beyond it. Labels with smaller k stay valid (mapping unchanged).
- Changing the stride clears nothing: off-stride labels are real measurements and are kept.
Mutators return the number of labels they removed; the GUI can call
clicks_cleared_by_start / clicks_cleared_by_length first to confirm with the user.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

__all__ = [
    "SCHEMA_VERSION", "Stage", "VideoEntry", "ScaleCalibration", "Session",
    "parse_leading_number", "sort_video_paths", "atomic_write_text", "HIDDEN", "UNKNOWN", "NO_DATA",
    "interp_periodic", "DEFAULT_SMOOTHING_S4", "DEFAULT_SLICE_MM", "DEFAULT_FEATURE_WIDTH_MM", "NOMINAL_MM_PER_PX",
]

SCHEMA_VERSION = 2   # 2: per-video "hidden" marks (version 1 files load with none)
# Resolved per-frame states besides a position (x, y); HIDDEN is also the mark value of a hidden label.
HIDDEN = "hidden"
UNKNOWN = "unknown"     # unlabelled and not fillable from its neighbours
NO_DATA = "no_data"     # past the end of this video's file (longest-breath crop)

# Fusion settings (fusion.py docstring). Smoothing lambda is per s^4 so it does not depend on the frame rate.
DEFAULT_SMOOTHING_S4 = 1e-3
DEFAULT_SLICE_MM = 3.0            # elevational slice thickness
DEFAULT_FEATURE_WIDTH_MM = 5.0    # used while no feature width is measured
NOMINAL_MM_PER_PX = 0.2           # converts the mm defaults above when no scale is set
_LEADING_NUM = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)")


class Stage(str, Enum):
    """Workflow stages in order; stored for resuming, not enforced by the core."""
    IMPORT = "import"   # load videos, assign angles
    START = "start"     # pick first inhalation frame per video
    END = "end"         # pick last exhalation frame per video, or skip
    CLICK = "click"     # click the feature on slice frames
    ORIENT = "orient"   # +x direction label on reference video, y flip
    SCALE = "scale"     # scale-bar calibration
    WIDTH = "width"     # feature width on frame 0 of each video (optional)
    EXPORT = "export"


def parse_leading_number(path: str | Path) -> float | None:
    """Leading number of the file name, e.g. '020_cropped.mp4' -> 20.0."""
    m = _LEADING_NUM.match(Path(path).name)
    return float(m.group(1)) if m else None


def sort_video_paths(paths: list[str | Path]) -> list[str]:
    """Sort by leading filename number (numbered first), then by name."""
    def key(p):
        n = parse_leading_number(p)
        return (n is None, n if n is not None else 0.0, Path(p).name.lower())
    return [str(p) for p in sorted(paths, key=key)]


def interp_periodic(angles, values, at: float, period: float = 180.0) -> float:
    """Linear interpolation of values(angle) with the given period between the nearest measured angles on
    either side (wrapping); one angle -> constant. Repeated angles (mod period) are averaged."""
    by: dict[float, list[float]] = {}
    for a, v in zip(angles, values):
        by.setdefault(round(a % period, 9), []).append(float(v))
    xs = sorted(by)
    if not xs:
        raise ValueError("no values to interpolate")
    ys = [sum(by[a]) / len(by[a]) for a in xs]
    if len(xs) == 1:
        return ys[0]
    t = at % period
    j = bisect.bisect_right(xs, t)
    a0, y0 = (xs[j - 1], ys[j - 1]) if j > 0 else (xs[-1] - period, ys[-1])
    a1, y1 = (xs[j], ys[j]) if j < len(xs) else (xs[0] + period, ys[0])
    return y0 + (y1 - y0) * (t - a0) / (a1 - a0)


def _runs(ks: list[int]) -> list[tuple[int, int]]:
    """Sorted ints -> inclusive (first, last) runs of consecutive values."""
    out: list[tuple[int, int]] = []
    for k in ks:
        if out and k == out[-1][1] + 1:
            out[-1] = (out[-1][0], k)
        else:
            out.append((k, k))
    return out


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass
class VideoEntry:
    path: str
    angle_deg: float = 0.0
    start: int | None = None
    end: int | None = None              # inclusive; only used when Session.use_end_frames
    frame_count: int | None = None      # decodable frames (VideoSource.frame_count)
    fps: float | None = None
    clicks: dict[int, tuple[float, float]] = field(default_factory=dict)  # k -> (px, py) full-res pixels
    hidden: set[int] = field(default_factory=set)   # k marked "feature not visible"; disjoint from clicks, never 0
    width: tuple[tuple[float, float], tuple[float, float]] | None = None   # feature edges on slice 0 (px)

    @property
    def width_px(self) -> float | None:
        """Lateral (image-x) separation of the two edge clicks."""
        return None if self.width is None else abs(self.width[1][0] - self.width[0][0])

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class ScaleCalibration:
    p1: tuple[float, float] | None = None   # full-res pixels
    p2: tuple[float, float] | None = None
    mm: float | None = None                 # real distance between p1 and p2
    video_index: int | None = None          # where the points were clicked (for redisplay only)
    frame: int | None = None                # video frame index (not slice index)

    @property
    def px_distance(self) -> float | None:
        if self.p1 is None or self.p2 is None:
            return None
        return math.dist(self.p1, self.p2)

    @property
    def mm_per_px(self) -> float | None:
        """None until both points and a positive mm distance are set. Assumes square pixels."""
        d = self.px_distance
        if not d or not self.mm or self.mm <= 0:
            return None
        return self.mm / d


@dataclass
class Session:
    videos: list[VideoEntry] = field(default_factory=list)
    angle_mode: str = "fixed"           # "fixed" | "filename" | "custom" (informational)
    spacing_deg: float = 20.0
    use_end_frames: bool = False
    stride: int = 1
    x_positive: str | None = None       # image direction that is +x on the reference video: "right" | "left"
    flip_y: bool = False                # False: lateral axis (cos t, sin t); True: (cos t, -sin t)
    scale: ScaleCalibration = field(default_factory=ScaleCalibration)
    stage: Stage = Stage.IMPORT
    smoothing: float = DEFAULT_SMOOTHING_S4   # lambda in s^4 (fusion.py)
    slice_mm: float = DEFAULT_SLICE_MM

    # -- construction / angles -------------------------------------------
    @classmethod
    def from_paths(cls, paths: list[str | Path], spacing_deg: float | None = None) -> "Session":
        """Sorted session; angles from filenames if every file has a leading number, else fixed spacing.

        Default spacing is 180/N (N views spanning a half turn), or the uniform
        filename spacing when the filename angles are uniform.
        """
        paths = sort_video_paths([str(Path(p).resolve()) for p in paths])
        s = cls(videos=[VideoEntry(path=p) for p in paths])
        n = len(paths)
        s.spacing_deg = spacing_deg if spacing_deg is not None else (180.0 / n if n else 20.0)
        if not s.apply_filename_angles():
            s.set_fixed_spacing(s.spacing_deg)
        elif spacing_deg is None and n > 1:
            diffs = {round(b.angle_deg - a.angle_deg, 9) for a, b in zip(s.videos, s.videos[1:])}
            if len(diffs) == 1:
                s.spacing_deg = diffs.pop()
        return s

    def add_videos(self, paths: list[str | Path]) -> list[int]:
        """Add new files (duplicates skipped), keep sorted order, picks and EVERY existing angle.

        A new video gets its filename angle if that is in [0, 360) and not already
        used (mod 360); otherwise the largest angle so far + spacing_deg. angle_mode
        becomes "custom" unless all angles still follow the old mode. scale.video_index
        follows its video through the re-sort. Returns the indices of the added videos.
        """
        have = {str(Path(v.path).resolve()) for v in self.videos}
        new = []
        for p in paths:
            r = str(Path(p).resolve())
            if r not in have:
                have.add(r)
                new.append(r)
        if not new:
            return []
        if not self.videos:
            fresh = Session.from_paths(new)
            self.videos, self.angle_mode, self.spacing_deg = fresh.videos, fresh.angle_mode, fresh.spacing_deg
            return list(range(len(self.videos)))
        scale_path = (self.videos[self.scale.video_index].path
                      if self.scale.video_index is not None and self.scale.video_index < len(self.videos) else None)
        used = {round(v.angle_deg % 360, 9) for v in self.videos}
        last = max(v.angle_deg for v in self.videos)
        by_path = {v.path: v for v in self.videos}
        for p in sort_video_paths(new):
            n = parse_leading_number(p)
            if n is not None and 0 <= n < 360 and round(n, 9) not in used:
                a = n
            else:
                a = last + self.spacing_deg
            used.add(round(a % 360, 9))
            last = max(last, a)
            by_path[p] = VideoEntry(path=p, angle_deg=float(a))
        self.videos = [by_path[p] for p in sort_video_paths(list(by_path))]
        if scale_path is not None:
            self.scale.video_index = next(i for i, v in enumerate(self.videos) if v.path == scale_path)
        self._recheck_angle_mode()
        return [i for i, v in enumerate(self.videos) if v.path in new]

    def remove_video(self, i: int) -> int:
        """Remove video i; the others keep their angles. Returns clicks removed (its own + beyond a shorter L)."""
        v = self.videos.pop(i)
        if self.scale.video_index is not None:
            if self.scale.video_index == i:
                self.scale.video_index = self.scale.frame = None
            elif self.scale.video_index > i:
                self.scale.video_index -= 1
        self._recheck_angle_mode()
        return len(v.clicks) + len(v.hidden) + self._prune_beyond_length()

    def _recheck_angle_mode(self) -> None:
        """angle_mode is informational: downgrade to "custom" when the angles no longer follow it."""
        if self.angle_mode == "fixed":
            ok = all(abs(v.angle_deg - i * self.spacing_deg) < 1e-9 for i, v in enumerate(self.videos))
        elif self.angle_mode == "filename":
            ok = all(parse_leading_number(v.path) == v.angle_deg for v in self.videos)
        else:
            ok = True
        if not ok:
            self.angle_mode = "custom"

    def angles_changed_by(self, op) -> list[int]:
        """Dry run: indices of videos with picks whose angle op(session) would change."""
        trial = Session.from_dict(self.to_dict())
        op(trial)
        return [i for i, (a, b) in enumerate(zip(self.videos, trial.videos))
                if (a.start is not None or a.clicks or a.hidden) and a.angle_deg != b.angle_deg]

    def set_fixed_spacing(self, spacing_deg: float) -> None:
        """angle_i = i * spacing in current (sorted) order."""
        self.spacing_deg = float(spacing_deg)
        for i, v in enumerate(self.videos):
            v.angle_deg = i * self.spacing_deg
        self.angle_mode = "fixed"

    def apply_filename_angles(self) -> bool:
        """Set every angle from its filename; returns False (no change) unless all parse,
        are unique and lie in [0, 360)."""
        nums = [parse_leading_number(v.path) for v in self.videos]
        if not nums or any(n is None or not 0 <= n < 360 for n in nums) or len(set(nums)) != len(nums):
            return False
        for v, n in zip(self.videos, nums):
            v.angle_deg = n
        self.angle_mode = "filename"
        return True

    def set_angle(self, i: int, angle_deg: float) -> None:
        self.videos[i].angle_deg = float(angle_deg)
        self.angle_mode = "custom"

    def set_video_info(self, i: int, frame_count: int, fps: float) -> int:
        """Record VideoSource metadata; returns clicks removed.

        A start or end beyond the decodable frame count is cleared (with that
        video's clicks for a cleared start); problems() then reports it as unset.
        """
        v = self.videos[i]
        v.frame_count, v.fps = int(frame_count), float(fps)
        n = 0
        if v.end is not None and v.end >= v.frame_count:
            v.end = None
        if v.start is not None and v.start >= v.frame_count:
            n += len(v.clicks) + len(v.hidden)
            v.clicks.clear()
            v.hidden.clear()
            v.width = None
            v.start = None
        return n + self._prune_beyond_length()

    # -- orientation -----------------------------------------------------
    def reference_video_index(self) -> int | None:
        """Video whose angle is closest to 0 deg (mod 360): where the +x label is made."""
        if not self.videos:
            return None
        return min(range(len(self.videos)),
                   key=lambda i: abs((self.videos[i].angle_deg + 180) % 360 - 180))

    @property
    def x_sign(self) -> int:
        """+1 if image-right is +lateral (also when x_positive is unset), -1 if image-left."""
        return -1 if self.x_positive == "left" else 1

    def lateral_axis(self, i: int) -> tuple[float, float]:
        """Video i's lateral axis in world x-y; delegates to fusion.lateral_axes (single convention)."""
        from .fusion import lateral_axes   # local: fusion imports session
        a = lateral_axes([self.videos[i].angle_deg], self.flip_y)[0]
        return float(a[0]), float(a[1])

    def angle_warnings(self) -> list[str]:
        """Geometry problems worth showing: shared angles (mod 180) and a reference far from 0 deg."""
        out = []
        seen: dict[float, str] = {}
        for v in self.videos:
            key = round(v.angle_deg % 180, 6)
            if key in seen:
                out.append(f"{seen[key]} and {v.name} share the same axis ({v.angle_deg % 180:g}° mod 180°)")
            else:
                seen[key] = v.name
        ri = self.reference_video_index()
        if ri is not None:
            off = abs((self.videos[ri].angle_deg + 180) % 360 - 180)
            if off > 45:
                out.append(f"no video near 0° (closest is {self.videos[ri].angle_deg:g}°): the +x label is not meaningful")
        return out

    # -- frames / slices -------------------------------------------------
    def set_start(self, i: int, frame: int | None) -> int:
        """Set/clear start frame; returns number of clicks removed."""
        v = self.videos[i]
        if frame is not None:
            frame = int(frame)
            if frame < 0 or (v.frame_count is not None and frame >= v.frame_count):
                raise ValueError(f"start {frame} out of range for {v.name}")
            if v.end is not None and frame > v.end:
                if self.use_end_frames:
                    raise ValueError(f"start {frame} after end {v.end} for {v.name}")
                v.end = None     # stale end (ends are off): drop it rather than block the start
        if frame == v.start:
            return 0
        removed = len(v.clicks) + len(v.hidden)
        v.clicks.clear()
        v.hidden.clear()
        v.width = None                  # measured on slice 0, which just moved
        v.start = frame
        return removed + self._prune_beyond_length()

    def set_end(self, i: int, frame: int | None) -> int:
        """Set/clear inclusive end frame; returns number of clicks removed."""
        v = self.videos[i]
        if frame is not None:
            frame = int(frame)
            if frame < 0 or (v.frame_count is not None and frame >= v.frame_count):
                raise ValueError(f"end {frame} out of range for {v.name}")
            if v.start is not None and frame < v.start:
                raise ValueError(f"end {frame} before start {v.start} for {v.name}")
        v.end = frame
        return self._prune_beyond_length()

    def set_use_end_frames(self, use: bool) -> int:
        self.use_end_frames = bool(use)
        return self._prune_beyond_length()

    def set_stride(self, stride: int) -> None:
        if int(stride) < 1:
            raise ValueError("stride must be >= 1")
        self.stride = int(stride)

    def available_length(self, i: int) -> int | None:
        """Slice length video i alone could provide, or None if not yet determined."""
        v = self.videos[i]
        if v.start is None:
            return None
        if self.use_end_frames:
            n = None if v.end is None else v.end - v.start + 1
        else:
            n = None if v.frame_count is None else v.frame_count - v.start
        return n if n is not None and n > 0 else None

    def common_length(self) -> int | None:
        """L over available_length: max with end frames (longest marked breath), else min (shortest run).
        None until every video determines it."""
        lens = [self.available_length(i) for i in range(len(self.videos))]
        if not lens or any(n is None for n in lens):
            return None
        return max(lens) if self.use_end_frames else min(lens)

    def limiting_videos(self) -> list[int]:
        """Videos whose available length equals L: the shortest run, or with end frames the longest breath."""
        L = self.common_length()
        return [] if L is None else [i for i in range(len(self.videos)) if self.available_length(i) == L]

    def data_length(self, i: int) -> int | None:
        """Slice indices [0, n) that exist in video i's file; n < L only when the longest-breath crop runs
        past the end of this file (those k are NO_DATA)."""
        L = self.common_length()
        v = self.videos[i]
        if L is None or v.start is None:
            return None
        return L if v.frame_count is None else max(0, min(L, v.frame_count - v.start))

    def video_frame(self, i: int, k: int) -> int:
        """Video frame index shown at slice index k."""
        start = self.videos[i].start
        if start is None:
            raise ValueError(f"no start frame for video {i}")
        return start + int(k)

    def grid_indices(self, i: int | None = None) -> list[int]:
        """First-pass grid 0, stride, 2*stride, ... plus the last frame: of [0, L), or of video i's data."""
        n = self.common_length() if i is None else self.data_length(i)
        if not n or n <= 0:
            return []
        ks = list(range(0, n, self.stride))
        if ks[-1] != n - 1:
            ks.append(n - 1)
        return ks

    def required_indices(self, i: int | None = None) -> list[int]:
        """Frames of video i that must be labelled (click or hidden). Without i: grid_indices() over [0, L).

        required(i) = G | T1 | T2, G = grid_indices(i):
        T1: for consecutive grid frames a < b both labelled with different kinds (click vs hidden),
            every frame strictly between (the visibility changes somewhere in there; second pass).
            Labelling inside never shrinks T1, so every such frame gets its own label.
        T2: for consecutive labelled frames a < b (off-grid labels included) of different kinds with
            b - a > 1 and no grid frame between them, the frames strictly between.
        Everything else is filled from its labelled neighbours (resolved_states).
        """
        if i is None:
            return self.grid_indices()
        grid = self.grid_indices(i)
        if not grid:
            return []
        lab = self.marks(i)
        req = set(grid)
        for a, b in zip(grid, grid[1:]):
            if a in lab and b in lab and (lab[a] == HIDDEN) != (lab[b] == HIDDEN):
                req.update(range(a + 1, b))
        ks = sorted(k for k in lab if k < grid[-1] + 1)
        for a, b in zip(ks, ks[1:]):
            if b - a > 1 and (lab[a] == HIDDEN) != (lab[b] == HIDDEN):
                j = bisect.bisect_right(grid, a)
                if j >= len(grid) or grid[j] >= b:          # no grid frame strictly between
                    req.update(range(a + 1, b))
        return sorted(req)

    def resolved_states(self, i: int) -> list:
        """Per k in [0, L): (x, y) position, HIDDEN, UNKNOWN or NO_DATA.

        Labels are themselves; between consecutive labels of the same kind, clicks interpolate linearly
        and hidden marks fill hidden; anything else unlabelled is UNKNOWN; k >= data_length(i) is NO_DATA.
        """
        L = self.common_length()
        n = self.data_length(i)
        if not L or n is None:
            return []
        lab = {k: m for k, m in self.marks(i).items() if k < n}
        out: list = [UNKNOWN] * n + [NO_DATA] * (L - n)
        ks = sorted(lab)
        for k in ks:
            out[k] = lab[k]
        for a, b in zip(ks, ks[1:]):
            ma, mb = lab[a], lab[b]
            if ma == HIDDEN and mb == HIDDEN:
                out[a + 1:b] = [HIDDEN] * (b - a - 1)
            elif ma != HIDDEN and mb != HIDDEN:
                for k in range(a + 1, b):
                    t = (k - a) / (b - a)
                    out[k] = (ma[0] + t * (mb[0] - ma[0]), ma[1] + t * (mb[1] - ma[1]))
        return out

    def frames_without_position(self, videos: list[int] | None = None) -> list[int]:
        """k in [0, L) where none of `videos` (default all) resolves to a position."""
        L = self.common_length()
        if not L:
            return []
        vids = range(len(self.videos)) if videos is None else videos
        has = [False] * L
        for i in vids:
            for k, st in enumerate(self.resolved_states(i)):
                if isinstance(st, tuple):
                    has[k] = True
        return [k for k in range(L) if not has[k]]

    # -- clicks ----------------------------------------------------------
    def _check_k(self, i: int, k: int) -> int:
        n = self.data_length(i)
        if n is None:
            raise ValueError("common length undetermined; set start (and end) frames first")
        if not 0 <= int(k) < n:
            raise IndexError(f"slice index {k} out of range [0, {n}) for {self.videos[i].name}")
        return int(k)

    def set_click(self, i: int, k: int, px: float, py: float) -> None:
        """Click at k (replaces a hidden mark). IndexError past the video's data (data_length)."""
        k = self._check_k(i, k)
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError(f"click ({px}, {py}) is not finite")
        self.videos[i].hidden.discard(k)
        self.videos[i].clicks[k] = (float(px), float(py))

    def set_hidden(self, i: int, k: int) -> None:
        """Mark k "not visible" (replaces a click). Frame 0 never: the feature is on the probe axis there."""
        k = self._check_k(i, k)
        if k == 0:
            raise ValueError("frame 0 cannot be marked not visible (the feature is on the probe axis)")
        self.videos[i].clicks.pop(k, None)
        self.videos[i].hidden.add(k)

    def remove_click(self, i: int, k: int) -> bool:
        return self.videos[i].clicks.pop(int(k), None) is not None

    def remove_hidden(self, i: int, k: int) -> bool:
        v = self.videos[i]
        had = int(k) in v.hidden
        v.hidden.discard(int(k))
        return had

    def get_mark(self, i: int, k: int):
        """(x, y), HIDDEN or None."""
        v = self.videos[i]
        return HIDDEN if k in v.hidden else v.clicks.get(k)

    def set_mark(self, i: int, k: int, m) -> None:
        """Inverse of get_mark (None removes either label)."""
        if m is None:
            self.remove_click(i, k)
            self.remove_hidden(i, k)
        elif m == HIDDEN:
            self.set_hidden(i, k)
        else:
            self.set_click(i, k, *m)

    def marks(self, i: int) -> dict:
        """{k: (x, y) | HIDDEN} for video i."""
        v = self.videos[i]
        return {**v.clicks, **{k: HIDDEN for k in v.hidden}}

    def clear_clicks(self, i: int | None = None) -> int:
        """Remove clicks and hidden marks; returns how many."""
        vids = self.videos if i is None else [self.videos[i]]
        n = sum(len(v.clicks) + len(v.hidden) for v in vids)
        for v in vids:
            v.clicks.clear()
            v.hidden.clear()
        return n

    def is_frame_done(self, i: int, k: int) -> bool:
        """The one definition of "frame k of video i needs no more work" (progress, advance, completeness)."""
        v = self.videos[i]
        return k in v.clicks or k in v.hidden

    def missing_clicks(self, i: int) -> list[int]:
        """Required frames of video i without a label (click or hidden)."""
        return [k for k in self.required_indices(i) if not self.is_frame_done(i, k)]

    def is_video_complete(self, i: int) -> bool:
        return bool(self.required_indices(i)) and not self.missing_clicks(i)

    def second_pass(self, i: int) -> list[int]:
        """Missing frames of video i once its whole grid is labelled (the transition frames); else []."""
        if any(not self.is_frame_done(i, k) for k in self.grid_indices(i)):
            return []
        return self.missing_clicks(i)

    def complete_videos(self) -> list[int]:
        return [i for i in range(len(self.videos)) if self.is_video_complete(i)]

    def next_missing(self, i: int, after: int = -1) -> int | None:
        """First required unclicked index > after (wrapping to the start), or None."""
        miss = self.missing_clicks(i)
        later = [k for k in miss if k > after]
        return (later or miss or [None])[0]

    def next_missing_pick(self, i: int, after: int = -1) -> tuple[int, int] | None:
        """(video, k) to do next: video i first (next_missing(i, after)), then the following videos
        in order (wrapping), each at its first missing index. None when nothing is missing."""
        n = len(self.videos)
        for d in range(n):
            vi = (i + d) % n
            k = self.next_missing(vi, after if d == 0 else -1)
            if k is not None:
                return vi, k
        return None

    def click_progress(self) -> tuple[int, int]:
        """(required frames labelled, required frames) summed over videos' own required sets."""
        done = total = 0
        for i in range(len(self.videos)):
            req = self.required_indices(i)
            total += len(req)
            done += sum(self.is_frame_done(i, k) for k in req)
        return done, total

    def clicks_cleared_by_start(self, i: int, frame: int | None) -> int:
        """How many labels (clicks + hidden marks) set_start(i, frame) would remove (dry run)."""
        return self._dry_run(lambda s: s.set_start(i, frame))

    def clicks_cleared_by_length(self, i: int | None = None, end: int | None = None,
                                 use_end_frames: bool | None = None) -> int:
        """Dry run of set_end(i, end) and/or set_use_end_frames(use_end_frames)."""
        def f(s):
            n = 0
            if use_end_frames is not None:
                n += s.set_use_end_frames(use_end_frames)
            if i is not None:
                n += s.set_end(i, end)
            return n
        return self._dry_run(f)

    def _dry_run(self, fn) -> int:
        return fn(Session.from_dict(self.to_dict()))

    def _prune_beyond_length(self) -> int:
        if self.common_length() is None:
            return 0
        n = 0
        for i, v in enumerate(self.videos):
            end = self.data_length(i)
            for k in [k for k in v.clicks if k >= end]:
                del v.clicks[k]
                n += 1
            gone = {k for k in v.hidden if k >= end}
            v.hidden -= gone
            n += len(gone)
        return n

    # -- feature width / out-of-plane extent --------------------------------
    def set_width(self, i: int, p1: tuple[float, float] | None, p2: tuple[float, float] | None) -> None:
        """Feature edges on video i's slice 0; None clears."""
        if p1 is None or p2 is None:
            self.videos[i].width = None
            return
        pts = tuple((float(a), float(b)) for a, b in (p1, p2))
        if not all(math.isfinite(c) for q in pts for c in q):
            raise ValueError("width points must be finite")
        self.videos[i].width = pts

    def mm_per_px_or_nominal(self) -> float:
        return self.scale.mm_per_px or NOMINAL_MM_PER_PX

    def measured_widths(self) -> list[int]:
        return [i for i, v in enumerate(self.videos) if v.width_px is not None]

    def feature_width_px_at(self, angle_deg: float) -> float:
        """Feature width seen by a probe at angle_deg: measured widths interpolated over angle (period 180),
        or DEFAULT_FEATURE_WIDTH_MM when none is measured."""
        m = self.measured_widths()
        if not m:
            return DEFAULT_FEATURE_WIDTH_MM / self.mm_per_px_or_nominal()
        return interp_periodic([self.videos[i].angle_deg for i in m], [self.videos[i].width_px for i in m],
                               angle_deg, 180.0)

    def half_extent_px(self, i: int) -> float:
        """h_i: out-of-plane half-extent of the feature for video i = half the width seen at theta_i + 90,
        in quadrature with half the slice thickness."""
        f = self.feature_width_px_at(self.videos[i].angle_deg + 90.0) / 2
        sl = self.slice_mm / self.mm_per_px_or_nominal() / 2
        return math.hypot(f, sl)

    # -- status ----------------------------------------------------------
    def problems(self) -> list[str]:
        """Human-readable reasons the session is not ready to export (empty when ready)."""
        out = []
        if not self.videos:
            return ["no videos"]
        for i, v in enumerate(self.videos):
            if v.start is None:
                out.append(f"{v.name}: no start frame")
            if self.use_end_frames and v.end is None:
                out.append(f"{v.name}: no end frame")
        if self.common_length() is not None:
            for i, v in enumerate(self.videos):
                m = len(self.missing_clicks(i))
                if m:
                    out.append(f"{v.name}: {m} frames unlabelled")
            comp = self.complete_videos()
            if comp:
                where = "any video" if len(comp) == len(self.videos) else "any fully labelled video"
                for a, b in _runs(self.frames_without_position(comp)):
                    out.append((f"frame {a}" if a == b else f"frames {a}–{b}") + f": not seen in {where} "
                               "(values are bridged)")
        if self.x_positive is None:
            out.append("+x direction not labelled")
        if self.scale.mm_per_px is None:
            out.append("scale not set (mm columns will be omitted)")
        return out

    # -- persistence -----------------------------------------------------
    def to_dict(self, base_dir: str | Path | None = None) -> dict[str, Any]:
        """JSON-able dict; with base_dir, each video also stores a path relative to it."""
        vids = []
        for v in self.videos:
            d = {
                "path": str(Path(v.path).absolute()),
                "angle_deg": v.angle_deg, "start": v.start, "end": v.end,
                "frame_count": v.frame_count, "fps": v.fps,
                "clicks": {str(k): list(xy) for k, xy in sorted(v.clicks.items())},
                "hidden": sorted(v.hidden),
                "width": None if v.width is None else [list(q) for q in v.width],
            }
            if base_dir is not None:
                try:
                    d["relpath"] = os.path.relpath(Path(v.path).absolute(), Path(base_dir).absolute())
                except ValueError:  # different drive on Windows
                    pass
            vids.append(d)
        sc = self.scale
        return {
            "version": SCHEMA_VERSION,
            "videos": vids,
            "angle_mode": self.angle_mode,
            "spacing_deg": self.spacing_deg,
            "use_end_frames": self.use_end_frames,
            "stride": self.stride,
            "x_positive": self.x_positive,
            "flip_y": self.flip_y,
            "scale": {"p1": list(sc.p1) if sc.p1 else None, "p2": list(sc.p2) if sc.p2 else None,
                      "mm": sc.mm, "video_index": sc.video_index, "frame": sc.frame},
            "stage": self.stage.value,
            "smoothing": self.smoothing,
            "slice_mm": self.slice_mm,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], base_dir: str | Path | None = None) -> "Session":
        """Inverse of to_dict. A missing absolute path falls back to relpath under base_dir.

        Raises ValueError for any malformed content (wrong types, non-finite or
        mis-shaped clicks, unknown stage...), never a bare TypeError/KeyError later.
        """
        if not isinstance(d, dict):
            raise ValueError(f"session must be a JSON object, not {type(d).__name__}")
        ver = d.get("version")
        if not isinstance(ver, int) or isinstance(ver, bool) or ver > SCHEMA_VERSION:
            raise ValueError(f"unsupported session version {ver!r} (this build reads <= {SCHEMA_VERSION})")
        try:
            return cls._from_dict(d, base_dir)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise ValueError(f"malformed session: {type(e).__name__}: {e}") from e

    @classmethod
    def _from_dict(cls, d: dict[str, Any], base_dir) -> "Session":
        def opt_int(x, what):
            if x is None:
                return None
            if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                raise ValueError(f"{what} must be a non-negative integer or null, got {x!r}")
            return x

        def num(x, what):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"{what} must be a finite number, got {x!r}")
            return float(x)

        def point(xy, what):
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                raise ValueError(f"{what} must be [x, y], got {xy!r}")
            return num(xy[0], what), num(xy[1], what)

        videos = d["videos"]
        if not isinstance(videos, list):
            raise ValueError("'videos' must be a list")
        vids = []
        for j, vd in enumerate(videos):
            if not isinstance(vd, dict) or not isinstance(vd.get("path"), str):
                raise ValueError(f"video {j}: needs a 'path' string")
            path = vd["path"]
            if base_dir is not None and not Path(path).exists() and isinstance(vd.get("relpath"), str):
                cand = (Path(base_dir) / vd["relpath"]).resolve()
                if cand.exists():
                    path = str(cand)
            clicks = vd.get("clicks") or {}
            if not isinstance(clicks, dict):
                raise ValueError(f"video {j}: 'clicks' must be an object")
            fps = vd.get("fps")
            v = VideoEntry(
                path=path, angle_deg=num(vd.get("angle_deg", 0.0), f"video {j} angle"),
                start=opt_int(vd.get("start"), f"video {j} start"), end=opt_int(vd.get("end"), f"video {j} end"),
                frame_count=opt_int(vd.get("frame_count"), f"video {j} frame_count"),
                fps=None if fps is None else num(fps, f"video {j} fps"),
                clicks={int(k): point(xy, f"video {j} click {k}") for k, xy in clicks.items()},
            )
            if any(k < 0 for k in v.clicks):
                raise ValueError(f"video {j}: negative click index")
            hidden = vd.get("hidden") or []        # absent in version-1 files
            if not isinstance(hidden, list):
                raise ValueError(f"video {j}: 'hidden' must be a list")
            v.hidden = {opt_int(k, f"video {j} hidden index") for k in hidden}
            if None in v.hidden or 0 in v.hidden:
                raise ValueError(f"video {j}: frame 0 (or null) cannot be hidden")
            if v.hidden & set(v.clicks):
                raise ValueError(f"video {j}: frames {sorted(v.hidden & set(v.clicks))} are both clicked and hidden")
            wd = vd.get("width")
            if wd is not None:
                if not isinstance(wd, list) or len(wd) != 2:
                    raise ValueError(f"video {j}: 'width' must be [[x, y], [x, y]] or null")
                v.width = (point(wd[0], f"video {j} width"), point(wd[1], f"video {j} width"))
            vids.append(v)
        sd = d.get("scale") or {}
        if not isinstance(sd, dict):
            raise ValueError("'scale' must be an object")
        mm = sd.get("mm")
        s = cls(
            videos=vids,
            angle_mode=str(d.get("angle_mode", "custom")),
            spacing_deg=num(d.get("spacing_deg", 20.0), "spacing_deg"),
            use_end_frames=bool(d.get("use_end_frames", False)),
            stride=max(1, opt_int(d.get("stride", 1), "stride") or 1),
            x_positive=d.get("x_positive") if d.get("x_positive") in ("left", "right") else None,
            flip_y=bool(d.get("flip_y", False)),
            scale=ScaleCalibration(
                p1=point(sd["p1"], "scale p1") if sd.get("p1") else None,
                p2=point(sd["p2"], "scale p2") if sd.get("p2") else None,
                mm=None if mm is None else num(mm, "scale mm"),
                video_index=opt_int(sd.get("video_index"), "scale video_index"),
                frame=opt_int(sd.get("frame"), "scale frame"),
            ),
            stage=Stage(d.get("stage", Stage.IMPORT.value)),
            smoothing=num(d.get("smoothing", DEFAULT_SMOOTHING_S4), "smoothing"),
            slice_mm=num(d.get("slice_mm", DEFAULT_SLICE_MM), "slice_mm"),
        )
        if s.smoothing < 0 or s.slice_mm < 0:
            raise ValueError("smoothing and slice_mm must be >= 0")
        for i, v in enumerate(s.videos):   # re-validate frames against known counts (drops what can't be valid)
            if v.frame_count is not None:
                fps = v.fps
                s.set_video_info(i, v.frame_count, fps or 30.0)
                v.fps = fps
        return s

    def save(self, path: str | Path) -> None:
        """Atomic JSON write (temp file + os.replace)."""
        path = Path(path)
        atomic_write_text(path, json.dumps(self.to_dict(base_dir=path.parent), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Session":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), base_dir=path.parent)

    def missing_files(self) -> list[int]:
        """Indices of videos whose path does not exist (e.g. after moving a session)."""
        return [i for i, v in enumerate(self.videos) if not Path(v.path).exists()]
