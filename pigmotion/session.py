"""Session state for the pigMotion workflow, with JSON persistence.

Click invalidation rules (clicks are keyed by slice index k; video frame = start + k):
- Changing a video's start frame clears that video's clicks (k -> frame mapping moved).
- Changing an end frame, toggling use_end_frames, or a start change that
  shortens the common length L drops clicks with k >= L in every video.
  Clicks with k < L stay valid because their k -> frame mapping is unchanged.
- Changing the stride clears nothing: off-stride clicks are real measurements
  and are kept and used as interpolation knots.
Mutators return the number of clicks they removed; the GUI can call
clicks_cleared_by_start / clicks_cleared_by_length first to confirm with the user.
"""
from __future__ import annotations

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
    "parse_leading_number", "sort_video_paths", "atomic_write_text",
]

SCHEMA_VERSION = 1
_LEADING_NUM = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)")


class Stage(str, Enum):
    """Workflow stages in order; stored for resuming, not enforced by the core."""
    IMPORT = "import"   # load videos, assign angles
    START = "start"     # pick first inhalation frame per video
    END = "end"         # pick last exhalation frame per video, or skip
    CLICK = "click"     # click the feature on slice frames
    ORIENT = "orient"   # +x direction label on reference video, y flip
    SCALE = "scale"     # scale-bar calibration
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
        return len(v.clicks) + self._prune_beyond_length()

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
                if (a.start is not None or a.clicks) and a.angle_deg != b.angle_deg]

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
            n += len(v.clicks)
            v.clicks.clear()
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
        removed = len(v.clicks)
        v.clicks.clear()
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
        """L = min over videos of available_length; None until every video determines it."""
        lens = [self.available_length(i) for i in range(len(self.videos))]
        if not lens or any(n is None for n in lens):
            return None
        return min(lens)

    def limiting_videos(self) -> list[int]:
        """Videos whose available length equals L (the ones cropping everyone else)."""
        L = self.common_length()
        return [] if L is None else [i for i in range(len(self.videos)) if self.available_length(i) == L]

    def video_frame(self, i: int, k: int) -> int:
        """Video frame index shown at slice index k."""
        start = self.videos[i].start
        if start is None:
            raise ValueError(f"no start frame for video {i}")
        return start + int(k)

    def required_indices(self) -> list[int]:
        """Slice indices needing a click: 0, stride, 2*stride, ... plus L-1."""
        L = self.common_length()
        if not L or L <= 0:
            return []
        ks = list(range(0, L, self.stride))
        if ks[-1] != L - 1:
            ks.append(L - 1)
        return ks

    # -- clicks ----------------------------------------------------------
    def set_click(self, i: int, k: int, px: float, py: float) -> None:
        L = self.common_length()
        if L is None:
            raise ValueError("common length undetermined; set start (and end) frames first")
        if not 0 <= int(k) < L:
            raise IndexError(f"slice index {k} out of range [0, {L})")
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError(f"click ({px}, {py}) is not finite")
        self.videos[i].clicks[int(k)] = (float(px), float(py))

    def remove_click(self, i: int, k: int) -> bool:
        return self.videos[i].clicks.pop(int(k), None) is not None

    def clear_clicks(self, i: int | None = None) -> int:
        vids = self.videos if i is None else [self.videos[i]]
        n = sum(len(v.clicks) for v in vids)
        for v in vids:
            v.clicks.clear()
        return n

    def missing_clicks(self, i: int) -> list[int]:
        clicks = self.videos[i].clicks
        return [k for k in self.required_indices() if k not in clicks]

    def is_video_complete(self, i: int) -> bool:
        return bool(self.required_indices()) and not self.missing_clicks(i)

    def complete_videos(self) -> list[int]:
        return [i for i in range(len(self.videos)) if self.is_video_complete(i)]

    def next_missing(self, i: int, after: int = -1) -> int | None:
        """First required unclicked index > after (wrapping to the start), or None."""
        miss = self.missing_clicks(i)
        later = [k for k in miss if k > after]
        return (later or miss or [None])[0]

    def click_progress(self) -> tuple[int, int]:
        """(required clicks done, required clicks total) across all videos."""
        req = self.required_indices()
        done = sum(k in v.clicks for v in self.videos for k in req)
        return done, len(req) * len(self.videos)

    def clicks_cleared_by_start(self, i: int, frame: int | None) -> int:
        """How many clicks set_start(i, frame) would remove (dry run)."""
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
        L = self.common_length()
        if L is None:
            return 0
        n = 0
        for v in self.videos:
            for k in [k for k in v.clicks if k >= L]:
                del v.clicks[k]
                n += 1
        return n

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
                    out.append(f"{v.name}: {m} frames unclicked")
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
        )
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
