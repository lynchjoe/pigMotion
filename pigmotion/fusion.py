"""Fuse per-video 2D feature tracks into one 3D displacement trajectory: a smoothed whole-breath fit.

Per video i with lateral axis a_i = (cos t_i, s sin t_i) (s = -1 if flip_y) and in-plane normal
n_i = a_i rotated by +90 deg; V_k = videos whose resolved state at k is a position:
    u_ik = x_sign * (px_i(k) - px_i(0))   lateral displacement, image-right
    w_ik = py_i(k) - py_i(0)              depth, +down = world +z
x/y: minimise over p_k = (x_k, y_k), p_0 = 0 (eliminated):
    sum_k sum_{V_k} (a_i.p_k - u_ik)^2 + sum_k sum_{V_k} mu_i (n_i.p_k)^2 + lam sum_k |p_{k+1} - 2 p_k + p_{k-1}|^2
z:  minimise sum_k sum_{V_k} (z_k - w_ik)^2 + lam sum_k (z_{k+1} - 2 z_k + z_{k-1})^2, z_0 = 0.
The mu term says "a video that sees the feature has it within h_i of its plane": mu_i = (sigma / h_i)^2,
clamped to MU_RANGE; sigma = pick noise (measured as the lateral data-term RMS of a first pass with
SIGMA_DEFAULT_PX, clamped to SIGMA_RANGE, when there are >= MIN_RESIDUALS residuals). h_i comes from
Session.half_extent_px (feature width + slice thickness).
lam = smoothing * fps^4 with smoothing in s^4, the frame-rate-free weight of integral |p''|^2 dt against
integral of the data term: a smoothing-spline cutoff near (n_views / smoothing)^(1/4) / (2 pi) Hz.
Frames with no view are bridged by the smoothness term (cubic through gaps, linear past the ends) and
flagged in `bridged`. Both systems are solved densely; singular ones (lam = 0 with gaps) by lstsq
(minimum norm). Pixels are assumed square, so one mm_per_px applies to x, y and z.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .session import DEFAULT_FEATURE_WIDTH_MM, DEFAULT_SLICE_MM, DEFAULT_SMOOTHING_S4, NOMINAL_MM_PER_PX, Session

__all__ = ["interpolate_track", "lateral_axes", "displacements", "fuse", "fuse_session", "session_tracks",
           "FusionResult", "METHOD", "SIGMA_DEFAULT_PX", "MU_RANGE", "SIGMA_RANGE", "DEFAULT_H_PX"]

METHOD = "smoothed-fit"
SIGMA_DEFAULT_PX = 3.0
MU_RANGE = (1e-4, 1.0)
SIGMA_RANGE = (0.2, 20.0)
MIN_RESIDUALS = 20
DEFAULT_H_PX = math.hypot(DEFAULT_FEATURE_WIDTH_MM / 2, DEFAULT_SLICE_MM / 2) / NOMINAL_MM_PER_PX


def interpolate_track(clicks: Mapping[int, tuple[float, float]], length: int) -> np.ndarray:
    """Clicks {k: (px, py)} -> dense (length, 2) track, linear between knots, NaN outside [first, last].

    Clicks only; the session's own resolution (hidden marks, no data) is Session.resolved_states.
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
    xyz_px: np.ndarray                 # (L, 3) displacement from k=0, pixels (NaN only if no video is used)
    xyz_mm: np.ndarray | None          # (L, 3) or None without scale
    mm_per_px: float | None
    fps: float
    angles_deg: np.ndarray             # (V,)
    used: np.ndarray                   # (V,) bool: video contributed data
    tracks_px: np.ndarray              # (V, L, 2) resolved pixel tracks (NaN = no position)
    u_px: np.ndarray                   # (V, L) lateral displacement
    w_px: np.ndarray                   # (V, L) depth displacement
    lateral_residual_px: np.ndarray    # (V, L) a_i.p_k - u_ik where the video sees the feature (k >= 1)
    depth_residual_px: np.ndarray      # (V, L) z_k - w_ik, same mask
    lateral_rms_px: np.ndarray         # (V,) NaN for unused videos
    depth_rms_px: np.ndarray           # (V,)
    overall_lateral_rms_px: float
    overall_depth_rms_px: float
    n_views: np.ndarray                # (L,) videos with a position at k
    bridged: np.ndarray                # (L,) bool: no view, value from the smoothness term only
    mu: np.ndarray                     # (V,) out-of-plane weights used
    half_extent_px: np.ndarray         # (V,) h_i
    sigma_px: float                    # pick noise used for mu
    sigma_measured: bool               # sigma from the first-pass residuals (else SIGMA_DEFAULT_PX / given)
    smoothing: float                   # s^4
    x_sign: int = 1
    flip_y: bool = False
    names: list[str] = field(default_factory=list)
    method: str = METHOD

    @property
    def length(self) -> int:
        return len(self.frames)

    def bridged_frames(self) -> list[int]:
        return [int(k) for k in np.flatnonzero(self.bridged)]

    def summary(self) -> dict:
        """JSON-able settings and residual summary."""
        f = lambda a: None if not np.isfinite(a) else float(a)
        return {
            "method": self.method,
            "smoothing_s4": self.smoothing,
            "lambda_per_frame": self.smoothing * self.fps ** 4,
            "sigma_px": self.sigma_px,
            "sigma_measured": self.sigma_measured,
            "mu": [float(m) for m in self.mu],
            "half_extent_px": [float(h) for h in self.half_extent_px],
            "used_videos": [int(i) for i in np.flatnonzero(self.used)],
            "lateral_rms_px": [f(a) for a in self.lateral_rms_px],
            "depth_rms_px": [f(a) for a in self.depth_rms_px],
            "overall_lateral_rms_px": f(self.overall_lateral_rms_px),
            "overall_depth_rms_px": f(self.overall_depth_rms_px),
            "bridged_frames": self.bridged_frames(),
        }


def _rms(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.isfinite(a)
    n = m.sum(axis=axis)
    s = np.where(m, a * a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(n > 0, s / np.maximum(n, 1), np.nan))


def _smoother(L: int, lam: float) -> np.ndarray:
    """lam * R^T R for second differences over k = 0..L-1 with column k=0 dropped: (L-1, L-1)."""
    if L < 3 or lam <= 0:
        return np.zeros((max(L - 1, 0), max(L - 1, 0)))
    R = np.zeros((L - 2, L))
    j = np.arange(L - 2)
    R[j, j], R[j, j + 1], R[j, j + 2] = 1.0, -2.0, 1.0
    R = R[:, 1:]
    return lam * (R.T @ R)


def _solve(M: np.ndarray, b: np.ndarray, regular: bool) -> np.ndarray:
    """M x = b; minimum-norm least squares unless the caller established M is regular (never raises)."""
    if M.size == 0:
        return np.zeros(0)
    if regular:
        try:
            x = np.linalg.solve(M, b)
            if np.all(np.isfinite(x)):
                return x
        except np.linalg.LinAlgError:
            pass
    return np.linalg.lstsq(M, b, rcond=1e-12)[0]


def _fit_xy(u0, m, A, Nn, mu, S) -> np.ndarray:
    """(L, 2) p with p_0 = 0; u0 is u with zeros where m is False."""
    V, L = m.shape
    mf = m[:, 1:].astype(float)
    blocks = A[:, :, None] * A[:, None, :] + mu[:, None, None] * Nn[:, :, None] * Nn[:, None, :]
    B = np.einsum("vk,vab->kab", mf, blocks)
    rhs = np.einsum("vk,va->ka", u0[:, 1:], A)
    n = L - 1
    p = np.zeros((L, 2))
    if not S.any():                          # frames decouple: per-frame minimum-norm solve
        p[1:] = np.einsum("kab,kb->ka", np.linalg.pinv(B, rcond=1e-10), rhs)
        return p
    # with p_0 fixed the smoothness term's null space is p_k = k v; M is singular iff every data block
    # annihilates the same v, i.e. the summed blocks are singular
    ev = np.linalg.eigvalsh(B.sum(axis=0))
    regular = ev[1] > 0 and ev[0] > 1e-10 * ev[1]
    M = np.zeros((2 * n, 2 * n))
    j = np.arange(n)
    for a in range(2):
        for c in range(2):
            M[2 * j + a, 2 * j + c] = B[:, a, c]
    M[0::2, 0::2] += S
    M[1::2, 1::2] += S
    p[1:] = _solve(M, rhs.reshape(-1), regular).reshape(n, 2)
    return p


def _fit_z(w0, m, S) -> np.ndarray:
    L = m.shape[1]
    cnt = m[:, 1:].sum(axis=0).astype(float)
    z = np.zeros(L)
    if not S.any():
        z[1:] = np.where(cnt > 0, w0[:, 1:].sum(axis=0) / np.maximum(cnt, 1), 0.0)
        return z
    z[1:] = _solve(np.diag(cnt) + S, w0[:, 1:].sum(axis=0), bool(cnt.any()))
    return z


def fuse(
    tracks: np.ndarray,
    angles_deg,
    *,
    x_sign: int = 1,
    flip_y: bool = False,
    fps: float = 30.0,
    mm_per_px: float | None = None,
    names: list[str] | None = None,
    smoothing: float = DEFAULT_SMOOTHING_S4,
    half_extent_px=None,
    sigma_px: float | None = None,
    mu=None,
) -> FusionResult:
    """Fuse (V, L, 2) pixel tracks (NaN = no position) into a FusionResult (module docstring).

    half_extent_px: h_i, scalar or (V,) (default DEFAULT_H_PX); sigma_px: fixed pick noise instead of the
    measured one; mu: (V,) weights used as given (no clamp, no first pass) -- mu = 0 is plain least squares.
    A video has a position at k iff its track is finite at k and at 0.
    """
    tracks = np.asarray(tracks, float)
    V, L, _ = tracks.shape
    angles = np.asarray(angles_deg, float)
    u, w = displacements(tracks, x_sign)
    m = np.isfinite(u) & np.isfinite(w)
    u = np.where(m, u, np.nan)
    w = np.where(m, w, np.nan)
    u0, w0 = np.where(m, u, 0.0), np.where(m, w, 0.0)
    A = lateral_axes(angles, flip_y)
    Nn = np.stack([-A[:, 1], A[:, 0]], axis=-1)
    h = np.broadcast_to(np.asarray(DEFAULT_H_PX if half_extent_px is None else half_extent_px, float), (V,)).copy()
    S = _smoother(L, smoothing * fps ** 4)
    used = m.any(axis=1)
    nv = m.sum(axis=0)
    qa = m.copy()
    qa[:, :1] = False                       # k = 0 fits exactly by construction

    def lat_res(p):
        return np.where(qa, A @ p.T - u, np.nan)

    sigma, measured = (SIGMA_DEFAULT_PX if sigma_px is None else float(sigma_px)), False
    if L == 0:
        p, mu = np.zeros((0, 2)), np.zeros(V) if mu is None else np.broadcast_to(np.asarray(mu, float), (V,)).copy()
    elif mu is not None:
        mu = np.broadcast_to(np.asarray(mu, float), (V,)).copy()
        p = _fit_xy(u0, m, A, Nn, mu, S)
    else:
        clamp = lambda sg: np.clip((sg / np.maximum(h, 1e-9)) ** 2, *MU_RANGE)
        mu = clamp(sigma)
        p = _fit_xy(u0, m, A, Nn, mu, S)
        r = lat_res(p)
        if sigma_px is None and np.isfinite(r).sum() >= MIN_RESIDUALS:
            sigma, measured = float(np.clip(_rms(r), *SIGMA_RANGE)), True
            mu = clamp(sigma)
            p = _fit_xy(u0, m, A, Nn, mu, S)
    z = _fit_z(w0, m, S) if L else np.zeros(0)
    xyz = np.column_stack([p, z])
    if not used.any():
        xyz[:] = np.nan
    lres = lat_res(p)
    dres = np.where(qa, z[None, :] - w, np.nan)
    k = np.arange(L)
    return FusionResult(
        frames=k, t_s=k / fps, xyz_px=xyz,
        xyz_mm=None if mm_per_px is None else xyz * mm_per_px,
        mm_per_px=mm_per_px, fps=fps, angles_deg=angles, used=used,
        tracks_px=tracks, u_px=u, w_px=w,
        lateral_residual_px=lres, depth_residual_px=dres,
        lateral_rms_px=_rms(lres, axis=1), depth_rms_px=_rms(dres, axis=1),
        overall_lateral_rms_px=float(_rms(lres)), overall_depth_rms_px=float(_rms(dres)),
        n_views=nv, bridged=(nv == 0) & used.any(), mu=mu, half_extent_px=h, sigma_px=sigma,
        sigma_measured=measured, smoothing=float(smoothing),
        x_sign=x_sign, flip_y=flip_y, names=list(names or []),
    )


def session_tracks(session: Session, include_incomplete: bool = False) -> np.ndarray:
    """(V, L, 2) resolved positions (NaN for hidden / unknown / no data); incomplete videos all-NaN
    unless include_incomplete."""
    L = session.common_length()
    if not L:
        raise ValueError("common length undetermined; set start (and end) frames first")
    complete = set(session.complete_videos())
    tr = np.full((len(session.videos), L, 2), np.nan)
    for i in range(len(session.videos)):
        if include_incomplete or i in complete:
            for k, st in enumerate(session.resolved_states(i)):
                if isinstance(st, tuple):
                    tr[i, k] = st
    return tr


def fuse_session(session: Session, include_incomplete: bool = False, **fit) -> FusionResult:
    """fuse() with the session's resolved tracks, angles, conventions, smoothing and h_i.

    Only complete videos contribute, unless include_incomplete (then whatever resolves to a position,
    relative to a k=0 click). fps is the median of known video fps (30 if none). fit: overrides passed to
    fuse (smoothing, sigma_px, mu).
    """
    fps_list = [v.fps for v in session.videos if v.fps]
    return fuse(
        session_tracks(session, include_incomplete),
        [v.angle_deg for v in session.videos],
        x_sign=session.x_sign, flip_y=session.flip_y,
        fps=float(np.median(fps_list)) if fps_list else 30.0,
        mm_per_px=session.scale.mm_per_px,
        names=[v.name for v in session.videos],
        **{"smoothing": session.smoothing,
           "half_extent_px": [session.half_extent_px(i) for i in range(len(session.videos))], **fit},
    )
