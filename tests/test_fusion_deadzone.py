"""Dead-zone in-plane term: mu_i max(0, |n_i.p| - h_i)^2, solved by active set (fusion._fit_xy)."""
import numpy as np
import pytest

from pigmotion.fusion import DEFAULT_H_PX, PULL_MAX_ITER, fuse, fuse_session
from pigmotion.session import Session, VideoEntry

ANG9 = np.arange(0, 180, 20.0)
L = 131


def loop(amp=(10.0, 5.0, 40.0)):
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([amp[0] * (1 - np.cos(ph)) / 2, amp[1] * np.sin(ph), amp[2] * (1 - np.cos(ph)) / 2])


def project(p, ang=ANG9, noise=0.0, seed=0, visible=None):
    rng = np.random.default_rng(seed)
    t = np.radians(np.asarray(ang, float))
    a = np.stack([np.cos(t), np.sin(t)], -1)
    tr = np.empty((len(ang), len(p), 2))
    tr[..., 0] = 500 + a @ p[:, :2].T
    tr[..., 1] = 400 + p[None, :, 2]
    tr += rng.normal(0, noise, tr.shape)
    if visible is not None:
        tr[~np.asarray(visible)] = np.nan
    return tr


def gain(xyz, p):
    return (xyz * p).sum(0) / (p * p).sum(0)


@pytest.mark.parametrize("sigma", [2.0, 3.0, 5.0])
def test_all_views_amplitude_within_2_percent(sigma):
    p = loop()
    g = gain(fuse(project(p), ANG9, sigma_px=sigma).xyz_px, p)                # sigma sets mu; exact picks
    assert np.abs(g - 1).max() < 0.02, g
    gs = np.mean([gain(fuse(project(p, noise=sigma, seed=sd), ANG9).xyz_px, p) for sd in range(6)], 0)
    assert np.abs(gs - 1).max() < 0.02, gs                                    # real pick noise, sigma measured


def test_inside_every_dead_zone_is_exactly_the_mu0_fit():
    p = loop()                                                                # |offsets| <= 11 px < h = 14.6
    tr = project(p, noise=0.5, seed=3)
    r = fuse(tr, ANG9, sigma_px=3.0)
    assert r.mu.min() > 0
    np.testing.assert_array_equal(r.xyz_px, fuse(tr, ANG9, mu=0.0).xyz_px)
    assert r.pull_iterations == 0                                             # converged on the first check
    big = loop((60.0, 30.0, 40.0))                                            # now outside some zones
    assert fuse(project(big), ANG9, sigma_px=3.0).pull_iterations >= 1


def test_active_set_terminates_and_is_deterministic():
    p = loop((40.0, 20.0, 40.0))
    t = np.radians(ANG9)[:, None]
    vis = np.abs(-np.sin(t) * p[None, :, 0] + np.cos(t) * p[None, :, 1]) <= 6.0
    vis[:, 0] = True
    tr = project(p, noise=2.0, seed=4, visible=vis)
    runs = [fuse(tr, ANG9, half_extent_px=3.0, sigma_px=3.0) for _ in range(3)]   # mu = 1 (clamp), many active
    assert all(np.array_equal(runs[0].xyz_px, r.xyz_px) for r in runs[1:])
    assert all(r.pull_iterations == runs[0].pull_iterations for r in runs)
    assert 1 <= runs[0].pull_iterations < PULL_MAX_ITER and np.isfinite(runs[0].xyz_px).all()
    for kw in (dict(smoothing=0.0), dict(closed=False), dict(mu=[50.0] * 9)):
        r = fuse(tr, ANG9, half_extent_px=3.0, **kw)
        assert np.isfinite(r.xyz_px).all() and r.pull_iterations <= PULL_MAX_ITER


def test_fixed_point_respects_the_dead_zone():
    """At convergence every seen (i, k) beyond h_i has been pulled to within a small excess."""
    p = loop((40.0, 20.0, 40.0))
    r = fuse(project(p), ANG9, half_extent_px=5.0, mu=[100.0] * 9)              # stiff walls
    t = np.radians(ANG9)
    n = np.stack([-np.sin(t), np.cos(t)], -1)
    excess = np.abs(n @ r.xyz_px[:, :2].T) - 5.0
    free = fuse(project(p), ANG9, half_extent_px=5.0, mu=0.0)
    assert np.max(excess) < 0.05 * np.max(np.abs(n @ free.xyz_px[:, :2].T) - 5.0)


def test_measured_width_changes_h_and_the_pull_where_expected():
    """Single-view stretch beyond the zone: a smaller measured width at the perpendicular angle shrinks h and
    pulls that stretch further in; frames seen by both videos (inside both zones) do not move."""
    n = 80
    k = np.arange(n)
    p = np.column_stack([10 * np.sin(np.pi * k / (n - 1)), 0.33 * k, np.zeros(n)])
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=float(a), start=0, frame_count=n, fps=30.0)
                        for a in (0, 90)], stride=1, x_positive="right", smoothing=1e-5)
    tr = project(p, [0.0, 90.0])
    for i in range(2):
        for kk in range(n):
            if i == 1 and kk > 40:
                s.set_hidden(i, kk)
            else:
                s.set_click(i, kk, *tr[i, kk])
    wide = fuse_session(s, closed=False)
    assert wide.half_extent_px[0] == pytest.approx(DEFAULT_H_PX)
    s.set_width(1, (0.0, 0.0), (20.0, 0.0))     # 90 deg sees the feature 20 px wide -> h_0 uses it (0 + 90)
    narrow = fuse_session(s, closed=False)
    h0 = narrow.half_extent_px[0]
    assert h0 < wide.half_extent_px[0]
    assert narrow.xyz_px[-1, 1] < wide.xyz_px[-1, 1] and 0 < narrow.xyz_px[-1, 1] - h0 < 0.5   # just past h0
    np.testing.assert_allclose(narrow.xyz_px[:10], wide.xyz_px[:10], atol=1e-6)   # y < 3.3 px: inside both
