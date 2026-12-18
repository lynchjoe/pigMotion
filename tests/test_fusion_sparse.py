"""The sparse solves in fusion.py against references built here from the docstring's objective (stacked
least squares, no normal equations), the minimum-norm rule of the singular open fit, and cost linear in L."""
import time

import numpy as np
import pytest

from pigmotion.fusion import fuse

FPS = 30.0


def tracks(L, angles, seed=0, noise=0.5, visible=None):
    rng = np.random.default_rng(seed)
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    xyz = np.column_stack([20 * (1 - np.cos(ph)), 8 * np.sin(ph), 30 * (1 - np.cos(ph))])
    t = np.radians(np.asarray(angles, float))
    a = np.stack([np.cos(t), np.sin(t)], axis=-1)
    tr = np.empty((len(angles), L, 2))
    tr[..., 0] = 500 + a @ xyz[:, :2].T
    tr[..., 1] = 400 + xyz[None, :, 2]
    tr += rng.normal(0, noise, tr.shape)
    if visible is not None:
        tr[~np.asarray(visible)] = np.nan
    return tr


def stencils(L, closed):
    """Second-difference rows over p_0..p_{L-1} (closed: p_{L-1} is p_0, centres 0..L-2 mod L-1)."""
    if closed:
        N = L - 1
        R = np.zeros((N, L))
        for j in range(N):
            for d, c in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                R[j, (j + d) % N] += c
        return R
    R = np.zeros((L - 2, L))
    for j in range(L - 2):
        R[j, j:j + 3] = 1.0, -2.0, 1.0
    return R


def reference(tr, angles, smoothing, closed):
    """mu = 0 fit by one dense lstsq over the stacked data and smoothness rows; (L, 3)."""
    V, L, _ = tr.shape
    t = np.radians(np.asarray(angles, float))
    A = np.stack([np.cos(t), np.sin(t)], axis=-1)
    d = tr - tr[:, :1]
    seen = np.isfinite(d).all(axis=-1)
    free = np.arange(1, L - 1 if closed else L)
    R = np.sqrt(smoothing * FPS ** 4) * stencils(L, closed)
    rows, rhs = [], []
    for i, k in zip(*np.nonzero(seen)):
        r = np.zeros((L, 2))
        r[k] = A[i]
        rows.append(r.ravel())
        rhs.append(d[i, k, 0])
    for ax in range(2):
        for r1 in R:
            r = np.zeros((L, 2))
            r[:, ax] = r1
            rows.append(r.ravel())
            rhs.append(0.0)
    cols = np.concatenate([2 * free, 2 * free + 1])
    p = np.zeros(2 * L)
    p[cols] = np.linalg.lstsq(np.asarray(rows)[:, cols], np.asarray(rhs), rcond=None)[0]
    zr = [np.eye(L)[k] for i, k in zip(*np.nonzero(seen))] + list(R)
    zt = [d[i, k, 1] for i, k in zip(*np.nonzero(seen))] + [0.0] * len(R)
    z = np.zeros(L)
    z[free] = np.linalg.lstsq(np.asarray(zr)[:, free], np.asarray(zt), rcond=None)[0]
    return np.column_stack([p.reshape(L, 2), z])


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("L", [3, 4, 5, 9, 60, 121])
def test_matches_stacked_least_squares(L, closed):
    ang = [0.0, 50.0, 115.0]
    vis = np.ones((3, L), bool)
    if L > 20:                       # a gap no video sees (bridged) and views that come and go
        vis[:, L // 3:L // 3 + 7] = False
        vis[0, L // 2:] = False
        vis[2, 5:15] = False
    tr = tracks(L, ang, seed=L, visible=vis)
    r = fuse(tr, ang, fps=FPS, smoothing=1e-3, mu=0.0, closed=closed)
    np.testing.assert_allclose(r.xyz_px, reference(tr, ang, 1e-3, closed), atol=1e-7)


@pytest.mark.parametrize("L", [40, 200])
def test_one_view_open_fit_is_minimum_norm(L):
    """Open fit, one video: singular along p_k = k n (n = plane normal). Minimum norm: nothing out of plane,
    and in plane the unique 1D smoother of u, linear past the last labelled frame."""
    ang = [35.0]
    vis = np.ones((1, L), bool)
    vis[0, L // 2:] = False          # labelled prefix only, as in the middle of clicking
    tr = tracks(L, ang, seed=3, visible=vis)
    r = fuse(tr, ang, fps=FPS, smoothing=1e-3, mu=0.0, closed=False)
    a = np.array([np.cos(np.radians(35.0)), np.sin(np.radians(35.0))])
    n = np.array([-a[1], a[0]])
    p = r.xyz_px[:, :2]
    assert np.abs(p @ n).max() < 1e-9
    u = (tr[0, :, 0] - tr[0, 0, 0])[: L // 2]
    R = np.sqrt(1e-3 * FPS ** 4) * stencils(L, False)[:, 1:]
    D = np.eye(L)[1:L // 2, 1:]
    q = np.linalg.lstsq(np.vstack([D, R]), np.concatenate([u[1:], np.zeros(len(R))]), rcond=None)[0]
    np.testing.assert_allclose(p @ a, np.concatenate([[0.0], q]), atol=1e-6)
    tail = (p @ a)[L // 2 + 2:]
    np.testing.assert_allclose(np.diff(tail, 2), 0.0, atol=1e-7)


def test_long_recording_is_fast_and_exact_where_seen():
    """A minute of video (the dense solve took seconds here); noise-free picks of a slow path, so only the
    default smoothing's bias (~0.01 px) separates the fit from the truth."""
    L, ang = 2001, [0.0, 45.0, 90.0, 135.0]
    tr = tracks(L, ang, noise=0.0)
    fuse(tr[:, :50], ang, fps=FPS)                       # warm-up (imports, first factorisation)
    t0 = time.perf_counter()
    r = fuse(tr, ang, fps=FPS)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"fuse took {dt:.2f} s at L = {L}"
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    truth = np.column_stack([20 * (1 - np.cos(ph)), 8 * np.sin(ph), 30 * (1 - np.cos(ph))])
    np.testing.assert_allclose(r.xyz_px, truth, atol=0.05)
    assert not r.bridged.any() and r.closed and np.linalg.norm(r.closure_gap_px) < 0.05
    one = tr[:1].copy()                                  # first video only, first half labelled: singular open fits
    one[0, L // 2:] = np.nan
    t0 = time.perf_counter()
    r = fuse(one, ang[:1], fps=FPS)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"one-video fuse took {dt:.2f} s at L = {L}"
    assert np.abs(r.xyz_px[:, 1]).max() < 1e-9           # video at 0 deg: nothing along y
    np.testing.assert_allclose(r.xyz_px[: L // 2 - 5, 0], truth[: L // 2 - 5, 0], atol=0.05)
