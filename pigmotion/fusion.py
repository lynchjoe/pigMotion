"""Fuse per-video 2D feature tracks into one 3D displacement trajectory: a smoothed whole-breath fit.

Per video i with lateral axis a_i = (cos t_i, s sin t_i) (s = -1 if flip_y; the two components exchanged
with ref_axis = "y", i.e. the 0 deg image lies along world y) and in-plane normal
n_i = a_i rotated by +90 deg; V_k = videos whose resolved state at k is a position:
    u_ik = x_sign * (px_i(k) - px_i(0))   lateral displacement, image-right
    w_ik = py_i(k) - py_i(0)              depth, +down = world +z
x/y: minimise over p_k = (x_k, y_k), p_0 = 0 (eliminated):
    sum_k sum_{V_k} (a_i.p_k - u_ik)^2 + sum_k sum_{V_k} mu_i max(0, |n_i.p_k| - h_i)^2
        + lam sum_j |p_{j+1} - 2 p_j + p_{j-1}|^2
The middle (dead-zone) term is zero while the feature is within h_i of a seeing video's plane and quadratic in
the excess beyond: convex, piecewise quadratic. Solved by active set (_fit_xy): start from mu = 0; each round,
every seen (i, k) with |n_i.p_k| > h_i contributes mu_i (n_i.p_k - sign * h_i)^2, the rest nothing; re-solve
until the active set and signs repeat, at most PULL_MAX_ITER rounds. Deterministic; inactive single-view frames
keep the mu = 0 behaviour (minimum norm, i.e. the in-plane point, at lam = 0).
z:  minimise sum_k sum_{V_k} (z_k - w_ik)^2 + lam sum_j (z_{j+1} - 2 z_j + z_{j-1})^2, z_0 = 0.
Closed loop (always, `closed=False` is for tests and the closure gap): the breath is a cycle of N = L-1
distinct points 0..N-1 with frame L-1 == frame 0, so p_{L-1} = p_0 = 0 and z_{L-1} = 0 are eliminated too.
The smoothness sum runs over every centre j = 0..N-1 with indices mod N: the open fit's centres 1..L-2
(centre L-2 now reads p_{L-1} = p_0) plus the seam centre (p_{L-2}, p_0, p_1). Data at k = L-1 stays in the
objective but only enters through p_0, which is fixed: the constraint wins and smoothness spreads the
mismatch over the frames near the seam (their residuals include it). Open fit: centres 1..L-2 only, p_{L-1}
free. closure_gap = where that open fit (same lam, mu) ends.
The dead zone says "a video that sees the feature has it within h_i of its plane": mu_i = (sigma / h_i)^2,
clamped to MU_RANGE; sigma = pick noise (measured as the lateral data-term RMS of an OPEN first pass with
SIGMA_DEFAULT_PX, clamped to SIGMA_RANGE, when there are >= MIN_RESIDUALS residuals). h_i comes from
Session.half_extent_px (feature width + slice thickness). Inside the dead zone the term adds nothing, so it
no longer shrinks a feature that every view sees (the earlier quadratic mu_i (n_i.p)^2 did, by 1 / (1 + mu)).
lam = smoothing * fps^4 with smoothing in s^4, the frame-rate-free weight of integral |p''|^2 dt against
integral of the data term: a smoothing-spline cutoff near (n_views / smoothing)^(1/4) / (2 pi) Hz.
Frames with no view are bridged by the smoothness term (cubic through gaps, linear past the ends) and
flagged in `bridged`. Both systems are banded (each frame couples to its two neighbours either side; the
closed fit adds the seam entries) and solved by sparse LU, so the cost grows with L, not L^3. lam = 0
decouples the frames (per-frame pseudo-inverse). An open fit whose views leave a direction v unseen is singular
along p_k = k v; its minimum-norm solution has nothing along v and is the 1D fit along the seen direction
(_solve_xy). Pixels are assumed square, so one mm_per_px applies to x, y and z.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .session import DEFAULT_FEATURE_WIDTH_MM, DEFAULT_SLICE_MM, DEFAULT_SMOOTHING_S4, NOMINAL_MM_PER_PX, Session

__all__ = ["interpolate_track", "lateral_axes", "displacements", "fuse", "fuse_session", "session_tracks",
           "FusionResult", "METHOD", "SIGMA_DEFAULT_PX", "MU_RANGE", "SIGMA_RANGE", "DEFAULT_H_PX"]

METHOD = "smoothed-fit-dead-zone"
PULL_MAX_ITER = 25           # active-set rounds for the dead-zone pull (fusion.py docstring)
SIGMA_DEFAULT_PX = 3.0
MU_RANGE = (1e-4, 1.0)
SIGMA_RANGE = (0.2, 20.0)
MIN_RESIDUALS = 20
CLOSURE_WARN_MM = 1.0        # closure gap above this is flagged (5 px without a scale)
CLOSURE_WARN_PX = 5.0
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


def lateral_axes(angles_deg, flip_y: bool = False, ref_axis: str = "x") -> np.ndarray:
    """(V, 2) unit lateral axes in world x-y: (cos t, s sin t), s = -1 with flip_y; ref_axis "y" (the 0 deg
    image lies along world y) exchanges the two components."""
    if ref_axis not in ("x", "y"):
        raise ValueError(f"ref_axis must be 'x' or 'y', got {ref_axis!r}")
    t = np.radians(np.asarray(angles_deg, float))
    a = np.stack([np.cos(t), (-1 if flip_y else 1) * np.sin(t)], axis=-1)
    return a[..., ::-1] if ref_axis == "y" else a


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
    closed: bool                       # periodic fit: last frame == frame 0
    closure_gap_px: np.ndarray         # (3,) end point of the open fit with the same settings
    last_offset_px: np.ndarray         # (V, 2) each video's own (u, w) at k = L-1 (NaN: no position there)
    x_sign: int = 1
    flip_y: bool = False
    names: list[str] = field(default_factory=list)
    method: str = METHOD
    ref_axis: str = "x"
    pull_iterations: int = 0           # active-set rounds of the final fit

    @property
    def length(self) -> int:
        return len(self.frames)

    def bridged_frames(self) -> list[int]:
        return [int(k) for k in np.flatnonzero(self.bridged)]

    @property
    def closure_gap_norm_px(self) -> float:
        return float(np.linalg.norm(self.closure_gap_px))

    def closure_warning(self) -> bool:
        """Gap above CLOSURE_WARN_MM (CLOSURE_WARN_PX without a scale)."""
        g = self.closure_gap_norm_px
        if not np.isfinite(g):
            return False
        return g * self.mm_per_px > CLOSURE_WARN_MM if self.mm_per_px else g > CLOSURE_WARN_PX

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
            "pull_iterations": self.pull_iterations,
            "used_videos": [int(i) for i in np.flatnonzero(self.used)],
            "lateral_rms_px": [f(a) for a in self.lateral_rms_px],
            "depth_rms_px": [f(a) for a in self.depth_rms_px],
            "overall_lateral_rms_px": f(self.overall_lateral_rms_px),
            "overall_depth_rms_px": f(self.overall_depth_rms_px),
            "bridged_frames": self.bridged_frames(),
            "closed": self.closed,
            "closure_gap_px": [f(a) for a in self.closure_gap_px],
            "closure_gap_norm_px": f(self.closure_gap_norm_px),
            "closure_gap_mm": None if self.mm_per_px is None else [f(a * self.mm_per_px) for a in self.closure_gap_px],
            "closure_warning": self.closure_warning(),
            "last_frame_offset_px": [[f(a) for a in row] for row in self.last_offset_px],
        }


def _rms(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.isfinite(a)
    n = m.sum(axis=axis)
    s = np.where(m, a * a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(n > 0, s / np.maximum(n, 1), np.nan))


def _free(L: int, closed: bool) -> int:
    """Unknown frames 1..n: n = L-2 closed (k = L-1 is k = 0), L-1 open."""
    return max(L - 2 if closed else L - 1, 0)


def _smoother(L: int, lam: float, closed: bool = True) -> sp.csc_matrix:
    """lam * R^T R over the free frames 1..n (module docstring: stencil set), sparse (n, n): pentadiagonal,
    plus the frame 1 <-> frame n seam entries when closed."""
    n = _free(L, closed)
    if lam <= 0 or n == 0 or (not closed and L < 3):
        return sp.csc_matrix((n, n))
    if closed:                               # cycle of N = L-1 points, one stencil per centre, indices mod N
        N = L - 1
        j = np.arange(N)
        cols = np.concatenate([(j - 1) % N, j, (j + 1) % N])
    else:
        N = L
        j = np.arange(L - 2)
        cols = np.concatenate([j, j + 1, j + 2])
    vals = np.repeat([1.0, -2.0, 1.0], len(j))
    R = sp.coo_matrix((vals, (np.tile(j, 3), cols)), shape=(len(j), N)).tocsc()   # repeated entries add (N = 2)
    R = R[:, 1:]                              # p_0 = 0 eliminated
    return (lam * (R.T @ R)).tocsc()


def _solve(M, b: np.ndarray) -> np.ndarray:
    """M x = b for sparse symmetric M the caller established is regular, by sparse LU. Never raises: dense
    minimum-norm lstsq if the factorisation fails."""
    if M.shape[0] == 0:
        return np.zeros(0)
    try:
        x = spl.splu(sp.csc_matrix(M)).solve(b)
        if np.all(np.isfinite(x)):
            return x
    except RuntimeError:                     # "Factor is exactly singular"
        pass
    return np.linalg.lstsq(M.toarray(), b, rcond=1e-12)[0]


def _solve_xy(u0, m, A, Nn, wn, tn, S, closed: bool) -> np.ndarray:
    """(L, 2) p minimising the data term + sum wn (n_i.p_k - tn)^2 + smoothness, p_0 (and p_{L-1} closed) = 0.
    wn, tn: (V, L) active pull weights and targets (0 where inactive)."""
    V, L = m.shape
    n = _free(L, closed)
    p = np.zeros((L, 2))
    if n == 0:
        return p
    mf = m[:, 1:n + 1].astype(float)
    wk = wn[:, 1:n + 1]
    AA = A[:, :, None] * A[:, None, :]
    NN = Nn[:, :, None] * Nn[:, None, :]
    B = np.einsum("vk,vab->kab", mf, AA) + np.einsum("vk,vab->kab", wk, NN)
    rhs = np.einsum("vk,va->ka", u0[:, 1:n + 1], A) + np.einsum("vk,va->ka", wk * tn[:, 1:n + 1], Nn)
    if not S.count_nonzero():                # frames decouple: per-frame minimum-norm solve
        p[1:n + 1] = np.einsum("kab,kb->ka", np.linalg.pinv(B, rcond=1e-10), rhs)
        return p
    # p_0 fixed: the cyclic smoother's null space (constants) is gone, so M is regular. Open: the null space
    # is p_k = k v; M is singular iff every data block annihilates the same v (summed blocks singular).
    if not closed:
        ev, vec = np.linalg.eigh(B.sum(axis=0))
        if ev[1] <= 0:                       # no data at all: rhs = 0, minimum norm is p = 0
            return p
        if ev[0] <= 1e-10 * ev[1]:
            # every block is beta_k w w^T (v unseen; 1e-10 weaker counts as unseen, views ~1e-3 deg apart) and
            # S acts per axis, so the system splits: along w a regular 1D fit, along v S q = 0 -> q = 0
            w = vec[:, 1]
            q = _solve(sp.diags(np.einsum("kab,a,b->k", B, w, w)) + S, rhs @ w)
            p[1:n + 1] = q[:, None] * w
            return p
    # unknowns interleaved (x_1, y_1, x_2, ...): 2x2 data blocks on the diagonal + S on each axis
    M = sp.bsr_matrix((B, np.arange(n), np.arange(n + 1)), shape=(2 * n, 2 * n)) + sp.kron(S, sp.identity(2))
    p[1:n + 1] = _solve(M, rhs.reshape(-1)).reshape(n, 2)
    return p


def _fit_xy(u0, m, A, Nn, mu, h, S, closed: bool) -> tuple[np.ndarray, int]:
    """Dead-zone pull by active set: start from the mu = 0 fit; each round, every (i, k) seen with
    |n_i.p_k| > h_i gets mu_i (n_i.p_k - sign * h_i)^2, the rest nothing; re-solve until the active set and
    signs repeat (or PULL_MAX_ITER). Returns (p, rounds)."""
    V, L = m.shape
    zero = np.zeros((V, L))
    p = _solve_xy(u0, m, A, Nn, zero, zero, S, closed)
    if L == 0 or not np.any(mu > 0):
        return p, 0
    free = np.zeros(L, bool)
    free[1:_free(L, closed) + 1] = True
    key = np.zeros((V, L)).tobytes()                         # the mu = 0 fit has nothing active
    for it in range(1, PULL_MAX_ITER + 1):
        d = Nn @ p.T                                         # (V, L) out-of-plane offsets
        sgn = np.where(m & free[None] & (np.abs(d) > h[:, None]) & (mu[:, None] > 0), np.sign(d), 0.0)
        k2 = sgn.tobytes()
        if k2 == key:                                        # active set and signs unchanged: converged
            return p, it - 1
        key = k2
        on = sgn != 0
        p = _solve_xy(u0, m, A, Nn, np.where(on, mu[:, None], 0.0), sgn * h[:, None], S, closed)
    return p, PULL_MAX_ITER


def _fit_z(w0, m, S, closed: bool) -> np.ndarray:
    L = m.shape[1]
    n = _free(L, closed)
    z = np.zeros(L)
    if n == 0:
        return z
    cnt = m[:, 1:n + 1].sum(axis=0).astype(float)
    rhs = w0[:, 1:n + 1].sum(axis=0)
    if not S.count_nonzero():
        z[1:n + 1] = np.where(cnt > 0, rhs / np.maximum(cnt, 1), 0.0)
        return z
    if closed or cnt.any():                  # else: open with no data, singular along z_k = k, rhs = 0 -> z = 0
        z[1:n + 1] = _solve(sp.diags(cnt) + S, rhs)
    return z


def fuse(
    tracks: np.ndarray,
    angles_deg,
    *,
    x_sign: int = 1,
    flip_y: bool = False,
    ref_axis: str = "x",
    fps: float = 30.0,
    mm_per_px: float | None = None,
    names: list[str] | None = None,
    smoothing: float = DEFAULT_SMOOTHING_S4,
    half_extent_px=None,
    sigma_px: float | None = None,
    mu=None,
    closed: bool = True,
) -> FusionResult:
    """Fuse (V, L, 2) pixel tracks (NaN = no position) into a FusionResult (module docstring).

    half_extent_px: h_i, scalar or (V,) (default DEFAULT_H_PX); sigma_px: fixed pick noise instead of the
    measured one; mu: (V,) weights used as given (no clamp, no first pass) -- mu = 0 is plain least squares.
    A video has a position at k iff its track is finite at k and at 0. closed=False: the open fit (testing).
    """
    tracks = np.asarray(tracks, float)
    V, L, _ = tracks.shape
    angles = np.asarray(angles_deg, float)
    u, w = displacements(tracks, x_sign)
    m = np.isfinite(u) & np.isfinite(w)
    u = np.where(m, u, np.nan)
    w = np.where(m, w, np.nan)
    u0, w0 = np.where(m, u, 0.0), np.where(m, w, 0.0)
    A = lateral_axes(angles, flip_y, ref_axis)
    Nn = np.stack([-A[:, 1], A[:, 0]], axis=-1)
    h = np.broadcast_to(np.asarray(DEFAULT_H_PX if half_extent_px is None else half_extent_px, float), (V,)).copy()
    lam = smoothing * fps ** 4
    S = _smoother(L, lam, closed)
    used = m.any(axis=1)
    nv = m.sum(axis=0)
    qa = m.copy()
    qa[:, :1] = False                       # k = 0 fits exactly by construction

    def lat_res(p):
        return np.where(qa, A @ p.T - u, np.nan)

    sigma, measured = (SIGMA_DEFAULT_PX if sigma_px is None else float(sigma_px)), False
    if L == 0:
        p, mu = np.zeros((0, 2)), np.zeros(V) if mu is None else np.broadcast_to(np.asarray(mu, float), (V,)).copy()
        iters = 0
    elif mu is not None:
        mu = np.broadcast_to(np.asarray(mu, float), (V,)).copy()
        p, iters = _fit_xy(u0, m, A, Nn, mu, h, S, closed)
    else:
        clamp = lambda sg: np.clip((sg / np.maximum(h, 1e-9)) ** 2, *MU_RANGE)
        mu = clamp(sigma)
        if sigma_px is None:
            # sigma from the OPEN fit's residuals: the closed fit's seam mismatch is not pick noise
            r = lat_res(_fit_xy(u0, m, A, Nn, mu, h, S if not closed else _smoother(L, lam, False), False)[0])
            if np.isfinite(r).sum() >= MIN_RESIDUALS:
                sigma, measured = float(np.clip(_rms(r), *SIGMA_RANGE)), True
                mu = clamp(sigma)
        p, iters = _fit_xy(u0, m, A, Nn, mu, h, S, closed)
    z = _fit_z(w0, m, S, closed) if L else np.zeros(0)
    xyz = np.column_stack([p, z])
    if closed and L > 1:                     # where the open fit (same lam, mu) would end
        So = _smoother(L, lam, False)
        gap = np.append(_fit_xy(u0, m, A, Nn, mu, h, So, False)[0][-1], _fit_z(w0, m, So, False)[-1])
    else:
        gap = xyz[-1].copy() if L else np.zeros(3)
    if not used.any():
        xyz[:] = np.nan
        gap[:] = np.nan
    last = np.column_stack([u[:, -1], w[:, -1]]) if L else np.full((V, 2), np.nan)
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
        n_views=nv, bridged=(nv == 0) & used.any() & ((k < L - 1) | (not closed)), mu=mu, half_extent_px=h,
        sigma_px=sigma, sigma_measured=measured, smoothing=float(smoothing),
        closed=closed, closure_gap_px=gap, last_offset_px=last,
        x_sign=x_sign, flip_y=flip_y, names=list(names or []), pull_iterations=iters, ref_axis=ref_axis,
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
        x_sign=session.x_sign, flip_y=session.flip_y, ref_axis=session.ref_axis,
        fps=float(np.median(fps_list)) if fps_list else 30.0,
        mm_per_px=session.scale.mm_per_px,
        names=[v.name for v in session.videos],
        **{"smoothing": session.smoothing,
           "half_extent_px": [session.half_extent_px(i) for i in range(len(session.videos))], **fit},
    )
