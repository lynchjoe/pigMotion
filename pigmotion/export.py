"""Write the fused trajectory CSV and a companion JSON for reproducing the fusion."""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
from pathlib import Path

import numpy as np

from .fusion import FusionResult
from .fusion import __doc__ as _FUSION_DOC
from .session import Session, atomic_write_text

__all__ = ["csv_columns", "write_csv", "write_metadata_json", "export"]

CONVENTIONS = {
    "origin": "displacement from the feature position at synced frame k=0",
    "lateral_axis": "(cos theta, sin theta) in world x-y; (cos theta, -sin theta) if flip_y; the two components "
                    "exchanged if ref_axis is y (the 0 deg image lies along y)",
    "u": "x_sign * (image-x - image-x at k=0); x_sign=+1 if image-right is +ref_axis on the reference video",
    "right_at": "right_at_0 / right_at_90: world direction the right side of the image points along with the "
                "probe at 0 / 90 deg, as labelled in the Orientation step; x and y are the axes named there",
    "z": "+z is deeper (image down)",
    "frame": "synced slice index k; video frame = start + k",
    "nan": "empty x/y/z cell = no fused video at all",
    "n_views": "fused videos whose resolved state at k is a position (clicked or interpolated); "
               "0 = bridged: the value comes from the smoothness term only",
    "hidden": "per-video slice indices marked 'feature not visible'; frames between two hidden marks "
              "count as hidden, frames past a video's file end have no data",
}


def csv_columns(result: FusionResult) -> list[str]:
    cols = ["frame", "t_s", "x_px", "y_px", "z_px"]
    return cols + (["x_mm", "y_mm", "z_mm"] if result.xyz_mm is not None else []) + ["n_views"]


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
        w.writerow(row + [str(int(result.n_views[k]))])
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
        "version": 2,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "common_length": session.common_length(),
        "stride": session.stride,
        "grid_indices": session.required_indices(),
        "fps": result.fps,
        "fusion": {"method": result.method, "smoothing_s4": result.smoothing,
                   "lambda_per_frame": result.smoothing * result.fps ** 4, "slice_mm": session.slice_mm,
                   "sigma_px": result.sigma_px, "sigma_measured": result.sigma_measured,
                   "half_extent_px": [float(h) for h in result.half_extent_px],
                   "pull_iterations": result.pull_iterations,
                   "mu": [float(m) for m in result.mu],
                   "feature_width_measured": bool(session.measured_widths()),
                   "description": _FUSION_DOC.strip()},
        "videos": [
            {"name": v.name, "path": sd["videos"][i]["path"], "angle_deg": v.angle_deg,
             "start": v.start, "end": v.end if session.use_end_frames else None,
             "used_in_fusion": bool(result.used[i]),
             "position_frames": int(np.isfinite(result.u_px[i]).sum()),
             "feature_width_px": v.width_px,
             "data_length": session.data_length(i),
             "required_indices": session.required_indices(i),
             "clicks": sd["videos"][i]["clicks"],
             "hidden": sd["videos"][i]["hidden"]}
            for i, v in enumerate(session.videos)
        ],
        "conventions": {**CONVENTIONS, "x_positive": session.x_positive, "x_sign": session.x_sign,
                        "flip_y": session.flip_y, "ref_axis": session.ref_axis,
                        "right_at_0": session.right_side(0),
                        "right_at_90": session.right_side(90) if session.orientation_complete() else None,
                        "handedness": session.handedness_text(),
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
