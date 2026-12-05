"""The smoothed whole-breath fit (fusion.py docstring): smoothing, out-of-plane term, bridging."""
import math

import numpy as np
import pytest

from pigmotion.fusion import MU_RANGE, fuse, fuse_session
from pigmotion.session import Session, VideoEntry

FPS = 30.0


def path(L=90, amp=(20.0, 8.0, 30.0)):
    """Smooth breath: zero at k = 0, smooth everywhere."""
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([a * (1 - np.cos(ph)) / 2 for a in amp]) * [1, 1, 1] + \
        np.column_stack([np.zeros(L), 3 * np.sin(ph), np.zeros(L)])


def project(xyz, angles, flip_y=False, noise=0.0, seed=0, visible=None):
    rng = np.random.default_rng(seed)
    t = np.radians(np.asarray(angles, float))
    a = np.stack([np.cos(t), (-1 if flip_y else 1) * np.sin(t)], axis=-1)
    tr = np.empty((len(angles), len(xyz), 2))
    tr[..., 0] = 500 + a @ xyz[:, :2].T
    tr[..., 1] = 400 + xyz[None, :, 2]
    tr += rng.normal(0, noise, tr.shape)
    tr[:, 0] = (500, 400) if noise == 0 else tr[:, 0]
    if visible is not None:
        tr[~np.asarray(visible)] = np.nan
    return tr


def lam_frames(s4):
    return s4 * FPS ** 4


def test_exact_recovery_tolerance_tied_to_lambda():
    xyz = path()
    ang = [0.0, 60.0, 120.0]
    d = np.abs(np.diff(xyz, 2, axis=0)).max() + np.abs(np.diff(xyz, 4, axis=0)).max()
    prev = 0.0
    for s4 in (1e-8, 1e-6, 1e-4):
        r = fuse(project(xyz, ang), ang, smoothing=s4, mu=0.0)
        err = np.abs(r.xyz_px - xyz).max()
        # smoothing spline on exact data: error ~ lam / n_views * (4th difference inside, 2nd at the free end)
        assert err <= 2 * lam_frames(s4) / 1.5 * d + 1e-9, (s4, err)
        assert err >= prev
        prev = err
    assert (r.xyz_px[0] == 0).all()


def test_two_views_at_plus_minus_theta_recover_full_amplitude():
    L, d = 60, 10.0
    xyz = np.zeros((L, 3))
    xyz[:, 0] = d * (1 - np.cos(2 * np.pi * np.arange(L) / (L - 1))) / 2
    ang = [30.0, -30.0]
    r = fuse(project(xyz, ang), ang, smoothing=1e-6, half_extent_px=1e3)   # mu at its floor
    assert r.xyz_px[:, 0].max() == pytest.approx(d, rel=5e-3)                # not d cos 30 = 0.87 d
    assert np.abs(r.xyz_px[:, 1]).max() < 1e-6


def _single_view_stretch(mu, smoothing=1e-5):
    """0 deg sees x all along; 90 deg sees y only up to K. Truth y keeps rising at 0.33 px/frame, so its smooth
    continuation leaves 0 deg's dead zone (|y| <= h = 14.6 px) a few frames after K. Open fit: the closed loop
    would bring y back to 0 at the end by itself and hide the pull."""
    L, K = 80, 40
    k = np.arange(L)
    xyz = np.column_stack([10 * np.sin(np.pi * k / (L - 1)), 0.33 * k, np.zeros(L)])
    vis = np.ones((2, L), bool)
    vis[1, K + 1:] = False
    r = fuse(project(xyz, [0.0, 90.0], visible=vis), [0.0, 90.0], smoothing=smoothing, mu=[mu, mu], closed=False)
    return r, xyz, K


def test_single_view_stretch_is_pulled_back_to_the_dead_zone_edge():
    from pigmotion.fusion import DEFAULT_H_PX as h
    free, xyz, K = _single_view_stretch(0.0)
    assert free.xyz_px[-1, 1] > 25                                            # no pull: leaves the zone
    ends, excess = [], []
    for mu in (0.05, 0.5, 5.0):
        r, _, _ = _single_view_stretch(mu)
        y = r.xyz_px[:, 1]
        np.testing.assert_allclose(r.xyz_px[:, 0], xyz[:, 0], atol=0.01)     # along 0 deg's axis: its clicks
        np.testing.assert_allclose(y[:K - 3], xyz[:K - 3, 1], atol=0.1)      # both views: inside the zone, no pull
        assert 0.95 * h < y[-1] < h + 0.1                                    # pulled back to about h, not to 0
        assert np.abs(np.diff(y))[K - 3:K + 3].max() < 0.35                 # continuous through the transition
        ends.append(abs(y[-1] - h))
        excess.append(y[K + 1:].max() - h)
    assert ends[0] > ends[1] > ends[2] and excess[0] > excess[1]              # larger mu: held closer to h
    # lambda = 0: an inactive single-view frame keeps the minimum-norm (in-plane) point
    r, _, _ = _single_view_stretch(0.5, smoothing=0.0)
    np.testing.assert_allclose(r.xyz_px[K + 1:, 1], 0, atol=1e-9)


def test_gap_with_no_views_is_bridged_and_continues_entry_velocity():
    L, K, G = 70, 30, 12
    k = np.arange(L)
    xyz = np.column_stack([20 * np.sin(np.pi * k / (L - 1)) + 0.0, np.zeros(L), 0.5 * k])
    vis = np.ones((1, L), bool)
    vis[0, K + 1:K + 1 + G] = False
    r = fuse(project(xyz, [0.0], visible=vis), [0.0], smoothing=1e-4)
    assert r.bridged_frames() == list(range(K + 1, K + 1 + G))
    assert np.isfinite(r.xyz_px).all()
    x = r.xyz_px[:, 0]
    assert x[K + 1] > x[K] and x[K + 2] > x[K + 1]                           # keeps moving outward
    assert x[K + 1:K + 1 + G].max() > xyz[K, 0]                              # overshoots the last seen point
    assert np.abs(np.diff(x, 2)[K - 1:K + G + 1]).max() < 0.5               # smooth through the gap


def test_lambda_to_zero_is_per_frame_least_squares():
    rng = np.random.default_rng(3)
    ang = np.array([0.0, 50.0, 110.0])
    tr = project(path(), ang) + rng.normal(0, 1.0, (3, 90, 2))
    tr[:, 0] = (500, 400)
    t = np.radians(ang)
    A = np.stack([np.cos(t), np.sin(t)], axis=-1)
    u = tr[:, :, 0] - tr[:, :1, 0]
    want = np.array([np.linalg.lstsq(A, u[:, k], rcond=None)[0] for k in range(90)])
    zw = (tr[:, :, 1] - tr[:, :1, 1]).mean(axis=0)
    for s4 in (0.0, 1e-14):
        r = fuse(tr, ang, smoothing=s4, mu=0.0, closed=False)
        np.testing.assert_allclose(r.xyz_px[:, :2], want, atol=1e-6)
        np.testing.assert_allclose(r.xyz_px[:, 2], zw, atol=1e-6)
        r = fuse(tr, ang, smoothing=s4, mu=0.0)          # closed: the same except the pinned last frame
        np.testing.assert_allclose(r.xyz_px[:-1, :2], want[:-1], atol=1e-5)
        np.testing.assert_allclose(r.xyz_px[:-1, 2], zw[:-1], atol=1e-5)
        assert (r.xyz_px[-1] == 0).all()


def test_larger_lambda_reduces_noise():
    xyz = path()
    ang = [0.0, 60.0, 120.0]
    tr = project(xyz, ang, noise=1.0, seed=4)
    tr[:, 0] = (500, 400)
    errs = [np.sqrt(np.mean((fuse(tr, ang, smoothing=s4, mu=0.0).xyz_px - xyz) ** 2)) for s4 in (0.0, 1e-5, 1e-3)]
    assert errs[0] > errs[1] > errs[2]


def test_lambda_is_frame_rate_independent():
    amp = []
    for fps, L in ((30.0, 120), (60.0, 240)):
        xyz = path(L)
        r = fuse(project(xyz, [0.0, 90.0]), [0.0, 90.0], fps=fps, smoothing=1e-2, mu=0.0)
        amp.append(r.xyz_px[:, 0].max() / xyz[:, 0].max())
    assert amp[0] < 0.999 and amp[0] == pytest.approx(amp[1], abs=2e-3)


def test_flip_y():
    xyz = path()
    ang = [0.0, 60.0, 120.0]
    r = fuse(project(xyz, ang, flip_y=True), ang, flip_y=True, smoothing=1e-8, mu=0.0)
    np.testing.assert_allclose(r.xyz_px, xyz, atol=1e-3)


def test_one_video_only_and_mu_clamp():
    xyz = path()
    r = fuse(project(xyz, [40.0]), [40.0], smoothing=1e-8, half_extent_px=1e-6)
    t = math.radians(40)
    u = xyz[:, 0] * math.cos(t) + xyz[:, 1] * math.sin(t)
    np.testing.assert_allclose(r.xyz_px[:, :2], np.outer(u, [math.cos(t), math.sin(t)]), atol=1e-3)
    assert r.mu[0] == MU_RANGE[1]                                            # h -> 0 clamps mu
    assert fuse(project(xyz, [40.0]), [40.0], half_extent_px=1e9).mu[0] == MU_RANGE[0]


def test_sigma_measured_from_residuals():
    xyz = path()
    ang = [0.0, 60.0, 120.0]
    tr = project(xyz, ang, noise=2.0, seed=5)
    tr[:, 0] = (500, 400)
    r = fuse(tr, ang)
    # true sigma 2 px; the residual RMS keeps (1 - dof/N) of it: over seeds 0..19 the estimate spans
    # 1.76-2.13 px (seed 5: 1.86)
    assert r.sigma_measured and 1.7 < r.sigma_px < 2.2
    assert not fuse(tr, ang, sigma_px=3.0).sigma_measured
    assert not fuse(tr[:, :5], ang).sigma_measured                           # too few residuals: default


def test_nothing_finite_breaks_for_a_complete_session_with_gaps():
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=0, frame_count=30, fps=30.0)
                        for a in (0, 90)], stride=5, x_positive="right")
    for k in range(30):                        # 0 deg sees 0..18 and 25..; 90 deg sees 0 and 18..
        if k <= 18 or k >= 25:
            s.set_click(0, k, 100 + k, 50)
        else:
            s.set_hidden(0, k)
        if k == 0 or k >= 18:
            s.set_click(1, k, 300 + 0.2 * k, 60)
        else:
            s.set_hidden(1, k)
    assert s.complete_videos() == [0, 1]
    for kw in ({}, dict(smoothing=0.0), dict(smoothing=1.0), dict(mu=0.0)):
        r = fuse_session(s, **kw)
        assert np.isfinite(r.xyz_px).all() and r.bridged_frames() == [], kw
    s.set_hidden(1, 21)
    s.set_hidden(1, 22)                        # 21, 22 now seen by nobody
    r = fuse_session(s)
    assert r.bridged_frames() == [21, 22] and np.isfinite(r.xyz_px).all()
    assert np.isfinite(fuse_session(s, smoothing=0.0, mu=0.0).xyz_px).all()  # singular: minimum norm, no raise
