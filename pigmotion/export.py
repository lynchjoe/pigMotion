"""Write the fused trajectory CSV and a companion JSON for reproducing the fusion."""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
from pathlib import Path

import numpy as np

from .fusion import FusionResult
from .session import Session, atomic_write_text

__all__ = ["csv_columns", "write_csv", "write_metadata_json", "export"]

CONVENTIONS = {
    "origin": "displacement from the feature position at synced frame k=0",
    "lateral_axis": "(cos theta, sin theta) in world x-y; (cos theta, -sin theta) if flip_y",
    "u": "x_sign * (image-x - image-x at k=0); x_sign=+1 if image-right is +x on the reference video",
    "z": "+z is deeper (image down)",
    "frame": "synced slice index k; video frame = start + k",
    "nan": "empty CSV cell = undetermined (see fusion.py docstring)",
}


def csv_columns(result: FusionResult) -> list[str]:
    cols = ["frame", "t_s", "x_px", "y_px", "z_px"]
    return cols + (["x_mm", "y_mm", "z_mm"] if result.xyz_mm is not None else [])


def _fmt(v: float) -> str:
    return "" if not np.isfinite(v) else f"{v:.6g}"


def write_csv(result: FusionResult, path: str | Path) -> Path:
    """One row per synced frame; NaN written as an empty cell. Atomic write."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(csv_columns(result))
    for k in range(result.length):
        row = [str(int(result.frames[k])), f"{result.t_s[k]:.6f}", *map(_fmt, result.xyz_px[k])]
        if result.xyz_mm is not None:
            row += map(_fmt, result.xyz_mm[k])
        w.writerow(row)
    atomic_write_text(path, buf.getvalue())
    return Path(path)


def write_metadata_json(session: Session, result: FusionResult, path: str | Path) -> Path:
    """Raw clicks, angles, frames, scale, conventions and residuals.

    The "session" key is Session.to_dict(), so Session.from_dict(d["session"])
    followed by fuse_session() reproduces the trajectory.
    """
    path = Path(path)
    sd = session.to_dict(base_dir=path.parent)
    d = {
        "version": 1,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "common_length": session.common_length(),
        "stride": session.stride,
        "required_indices": session.required_indices(),
        "fps": result.fps,
        "videos": [
            {"name": v.name, "path": sd["videos"][i]["path"], "angle_deg": v.angle_deg,
             "start": v.start, "end": v.end if session.use_end_frames else None,
             "used_in_fusion": bool(result.used[i]),
             "clicks": sd["videos"][i]["clicks"]}
            for i, v in enumerate(session.videos)
        ],
        "conventions": {**CONVENTIONS, "x_positive": session.x_positive, "x_sign": session.x_sign,
                        "flip_y": session.flip_y,
                        "reference_video": session.reference_video_index()},
        "scale": {**sd["scale"], "px_distance": session.scale.px_distance,
                  "mm_per_px": session.scale.mm_per_px},
        "residuals": result.summary(),
        "session": sd,
    }
    atomic_write_text(path, json.dumps(d, indent=1))
    return path


def export(session: Session, result: FusionResult, csv_path: str | Path) -> tuple[Path, Path]:
    """Write <name>.csv and <name>.json side by side; returns both paths."""
    csv_path = Path(csv_path)
    return write_csv(result, csv_path), write_metadata_json(session, result, csv_path.with_suffix(".json"))
