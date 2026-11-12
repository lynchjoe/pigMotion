"""Fuse per-video 2D feature tracks into one 3D displacement trajectory.

Model, per synced frame k and video i with angle t_i and lateral axis
a_i = (cos t_i, s*sin t_i) (s = -1 if flip_y):
    u_i(k) = x_sign * (px_i(k) - px_i(0)) = a_i . (x, y)      lateral, image-right
    w_i(k) = py_i(k) - py_i(0)            = z                 depth, +down
z = mean_i w_i. (x, y) = least squares over the videos with data at k.

Undetermined components are NaN:
- no video with data at k                -> x, y, z NaN
- available axes span <= min_angle_sep   -> collinear: x known only if that
  axis is the x axis (t = 0/180), y only if it is the y axis (t = 90/270);
  otherwise both NaN.
Residuals: with n non-collinear views there are n-2 lateral degrees of
freedom, so lateral residuals are identically 0 for n <= 2.
Pixels are assumed square, so one mm_per_px applies to x, y and z.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .session import Session

__all__ = ["interpolate_track", "lateral_axes", "displacements", "fuse", "fuse_session", "FusionResult"]


def interpolate_track(clicks: Mapping[int, tuple[float, float]], length: int) -> np.ndarray:
    """Clicks {k: (px, py)} -> dense (length, 2) track, linear between knots.

    Every click inside [0, length) is a knot. NaN outside [first knot, last knot]
    (no extrapolation).
    """
    out = np.full((length, 2), np.nan)
    ks = sorted(k for k in clicks if 0 <= k < length)
    if not ks:
        return out
    kn = np.asarray(ks, float)
    pts = np.asarray([clicks[k] for k in ks], float)
    kk = np.arange(ks[0], ks[-1] + 1)
    out[ks[0]:ks[-1] + 1, 0] = np.interp(kk, kn, pts[:, 0])
    out[ks[0]:ks[-1] + 1, 1] = np.interp(kk, kn, pts[:, 1])
    return out


def lateral_axes(angles_deg, flip_y: bool = False) -> np.ndarray:
    """(V, 2) unit lateral axes in world x-y."""
    t = np.radians(np.asarray(angles_deg, float))
    return np.stack([np.cos(t), (-1 if flip_y else 1) * np.sin(t)], axis=-1)


def displacements(tracks: np.ndarray, x_sign: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(V, L, 2) pixel tracks -> u, w (V, L) relative to each video's k=0 (NaN if k=0 missing)."""
    d = tracks - tracks[:, :1, :]
    return x_sign * d[..., 0], d[..., 1]


@dataclass
class FusionResult:
    frames: np.ndarray                 # (L,) synced frame index k
    t_s: np.ndarray                    # (L,) k / fps
    xyz_px: np.ndarray                 # (L, 3) displacement from k=0, pixels
    xyz_mm: np.ndarray | None          # (L, 3) or None without scale
    mm_per_px: float | None
    fps: float
    angles_deg: np.ndarray             # (V,)
    used: np.ndarray                   # (V,) bool: video contributed data
    tracks_px: np.ndarray              # (V, L, 2) dense pixel tracks (NaN rows for unused)
    u_px: np.ndarray                   # (V, L) lateral displacement
    w_px: np.ndarray                   # (V, L) depth displacement
    lateral_residual_px: np.ndarray    # (V, L) u - a.(x, y); NaN where not computable
    depth_deviation_px: np.ndarray     # (V, L) w - z
    lateral_rms_px: np.ndarray         # (V,) NaN for unused videos
    depth_rms_px: np.ndarray           # (V,)
    overall_lateral_rms_px: float
    overall_depth_rms_px: float
    n_views: np.ndarray                # (L,) videos with data at k
    x_sign: int = 1
    flip_y: bool = False
    names: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.frames)

    def summary(self) -> dict:
        """JSON-able residual summary."""
        f = lambda a: None if not np.isfinite(a) else float(a)
        return {
            "used_videos": [int(i) for i in np.flatnonzero(self.used)],
            "lateral_rms_px": [f(a) for a in self.lateral_rms_px],
            "depth_rms_px": [f(a) for a in self.depth_rms_px],
            "overall_lateral_rms_px": f(self.overall_lateral_rms_px),
            "overall_depth_rms_px": f(self.overall_depth_rms_px),
            "lateral_dof": max(0, int(self.used.sum()) - 2),
        }


def _rms(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.isfinite(a)
    n = m.sum(axis=axis)
    s = np.where(m, a * a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(n > 0, s / np.maximum(n, 1), np.nan))


def fuse(
    tracks: np.ndarray,
    angles_deg,
    *,
    x_sign: int = 1,
    flip_y: bool = False,
    fps: float = 30.0,
    mm_per_px: float | None = None,
    min_angle_sep_deg: float = 1.0,
    names: list[str] | None = None,
) -> FusionResult:
    """Fuse (V, L, 2) pixel tracks (NaN = no data) into a FusionResult.

    A video contributes at frame k iff its track is finite at k and at 0.
    min_angle_sep_deg: views spanning less than this are treated as collinear.
    """
    tracks = np.asarray(tracks, float)
    V, L, _ = tracks.shape
    angles = np.asarray(angles_deg, float)
    u, w = displacements(tracks, x_sign)
    m = np.isfinite(u) & np.isfinite(w)                  # (V, L)
    u = np.where(m, u, np.nan)
    w = np.where(m, w, np.nan)
    A = lateral_axes(angles, flip_y)                     # (V, 2)
    mf = m.astype(float)
    u0 = np.where(m, u, 0.0)

    N = np.einsum("vl,va,vb->lab", mf, A, A)            # (L, 2, 2) normal matrices
    b = np.einsum("vl,va->la", u0, A)                    # (L, 2)
    n00, n11, n01 = N[:, 0, 0], N[:, 1, 1], N[:, 0, 1]
    tr = n00 + n11
    disc = np.sqrt(((n00 - n11) / 2) ** 2 + n01**2)
    lmax, lmin = tr / 2 + disc, tr / 2 - disc
    tol = np.tan(np.radians(min_angle_sep_deg) / 2) ** 2  # eigen ratio of 2 views min_angle_sep apart
    has = tr > 0
    full = has & (lmin > tol * lmax)
    deg = has & ~full

    xy = np.full((L, 2), np.nan)
    if full.any():
        xy[full] = np.linalg.solve(N[full], b[full][..., None])[..., 0]
    # Collinear: principal direction angle phi of N; exact x or y axis only.
    phi = 0.5 * np.arctan2(2 * n01, n00 - n11)
    eps = 1e-6
    x_only = deg & (np.abs(np.sin(phi)) < eps)
    y_only = deg & (np.abs(np.cos(phi)) < eps)
    xy[x_only, 0] = b[x_only, 0] / n00[x_only]
    xy[y_only, 1] = b[y_only, 1] / n11[y_only]

    nw = m.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(nw > 0, np.where(m, w, 0.0).sum(axis=0) / np.maximum(nw, 1), np.nan)
    xyz = np.column_stack([xy, z])

    # Projection of the fit on each axis; a missing component counts as 0 only
    # in the collinear case where that axis has no weight.
    xf = np.where(np.isfinite(xy[:, 0]), xy[:, 0], np.where(y_only, 0.0, np.nan))
    yf = np.where(np.isfinite(xy[:, 1]), xy[:, 1], np.where(x_only, 0.0, np.nan))
    fitted = A[:, :1] * xf[None] + A[:, 1:] * yf[None]   # (V, L)
    lat_res = u - fitted
    dep_dev = w - z[None]

    used = m.any(axis=1)
    lat_rms, dep_rms = _rms(lat_res, axis=1), _rms(dep_dev, axis=1)
    lat_rms[~used] = np.nan
    dep_rms[~used] = np.nan
    k = np.arange(L)
    return FusionResult(
        frames=k, t_s=k / fps, xyz_px=xyz,
        xyz_mm=None if mm_per_px is None else xyz * mm_per_px,
        mm_per_px=mm_per_px, fps=fps, angles_deg=angles, used=used,
        tracks_px=tracks, u_px=u, w_px=w,
        lateral_residual_px=lat_res, depth_deviation_px=dep_dev,
        lateral_rms_px=lat_rms, depth_rms_px=dep_rms,
        overall_lateral_rms_px=float(_rms(lat_res)), overall_depth_rms_px=float(_rms(dep_dev)),
        n_views=nw, x_sign=x_sign, flip_y=flip_y, names=list(names or []),
    )


def session_tracks(session: Session, include_incomplete: bool = False) -> np.ndarray:
    """(V, L, 2) interpolated tracks; incomplete videos are all-NaN unless include_incomplete."""
    L = session.common_length()
    if not L:
        raise ValueError("common length undetermined; set start (and end) frames first")
    complete = set(session.complete_videos())
    tr = np.full((len(session.videos), L, 2), np.nan)
    for i, v in enumerate(session.videos):
        if include_incomplete or i in complete:
            tr[i] = interpolate_track(v.clicks, L)
    return tr


def fuse_session(session: Session, include_incomplete: bool = False,
                 min_angle_sep_deg: float = 1.0) -> FusionResult:
    """fuse() with the session's tracks, angles and conventions.

    Only videos with every required index clicked contribute, unless
    include_incomplete (then any interpolable span after a k=0 click is used).
    fps is the median of known video fps (30 if none).
    """
    fps_list = [v.fps for v in session.videos if v.fps]
    return fuse(
        session_tracks(session, include_incomplete),
        [v.angle_deg for v in session.videos],
        x_sign=session.x_sign, flip_y=session.flip_y,
        fps=float(np.median(fps_list)) if fps_list else 30.0,
        mm_per_px=session.scale.mm_per_px, min_angle_sep_deg=min_angle_sep_deg,
        names=[v.name for v in session.videos],
    )
