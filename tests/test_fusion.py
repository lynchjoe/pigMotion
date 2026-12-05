import numpy as np
import pytest

from pigmotion.fusion import fuse, fuse_session, interpolate_track
from pigmotion.session import Session, VideoEntry

ANGLES = np.arange(0, 180, 20.0)
# no smoothing, no out-of-plane term, open end: plain per-frame least squares (the projected test paths do
# not return to the origin; tests/test_fusion_closed.py covers the closed loop)
LS = dict(smoothing=0.0, mu=0.0, closed=False)


def truth(L=120):
    k = np.arange(L)
    ph = 2 * np.pi * k / (L - 1)
    xyz = np.column_stack([12 * (1 - np.cos(ph)), -7 * np.sin(ph), 30 * (1 - np.cos(ph))])
    return xyz - xyz[0]


def project(xyz, angles, x_sign=1, flip_y=False, origin=(700.0, 500.0), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.radians(angles)
    ax, ay = np.cos(t), (-1 if flip_y else 1) * np.sin(t)
    u = xyz[None, :, 0] * ax[:, None] + xyz[None, :, 1] * ay[:, None]
    tr = np.empty((len(angles), len(xyz), 2))
    tr[..., 0] = origin[0] + x_sign * u
    tr[..., 1] = origin[1] + xyz[None, :, 2]
    return tr + rng.normal(0, noise, tr.shape)


def test_recovers_noisy_trajectory():
    xyz = truth()
    tr = project(xyz, ANGLES, noise=0.5)
    r = fuse(tr, ANGLES, fps=30.0, mm_per_px=0.1, **LS)
    # k=0 noise is shared by every later frame of a video, so allow a few sigma/sqrt(9)
    err = r.xyz_px - xyz
    # per-axis displacement noise: z ~ 0.5*sqrt(2)/3 = 0.24, x,y ~ 0.5*sqrt(2)*sqrt(2/9) = 0.33 -> RMS ~ 0.30
    assert 0.2 < np.sqrt(np.mean(err**2)) < 0.4
    assert np.all(np.abs(err) < 1.5)
    # default fit: smoothing removes most of that noise
    rs = fuse(tr, ANGLES, fps=30.0, mu=0.0, closed=False)
    assert np.sqrt(np.mean((rs.xyz_px - xyz) ** 2)) < 0.9 * np.sqrt(np.mean(err**2))   # k=0 bias stays
    np.testing.assert_allclose(r.xyz_mm, r.xyz_px * 0.1)
    np.testing.assert_allclose(r.t_s, np.arange(120) / 30)
    assert r.used.all() and (r.n_views == 9).all()
    # pick-noise QA: residual RMS of the order of the per-click noise (0.5 px, doubled by k=0 ref)
    # displacement noise 0.71 px; residual keeps (n - p)/n of the variance: lateral 7/9, depth 8/9
    assert 0.5 < r.overall_lateral_rms_px < 0.75
    assert 0.55 < r.overall_depth_rms_px < 0.8
    assert r.lateral_rms_px.shape == (9,) and r.method == "smoothed-fit-dead-zone" and not r.bridged.any()


def test_noiseless_exact_and_origin_zero():
    xyz = truth()
    r = fuse(project(xyz, ANGLES), ANGLES, **LS)
    np.testing.assert_allclose(r.xyz_px, xyz, atol=1e-9)
    assert (r.xyz_px[0] == 0).all()
    assert r.overall_lateral_rms_px < 1e-9


@pytest.mark.parametrize("x_sign", [1, -1])
@pytest.mark.parametrize("flip_y", [False, True])
def test_sign_conventions_roundtrip(x_sign, flip_y):
    xyz = truth()
    r = fuse(project(xyz, ANGLES, x_sign, flip_y), ANGLES, x_sign=x_sign, flip_y=flip_y, **LS)
    np.testing.assert_allclose(r.xyz_px, xyz, atol=1e-9)


def test_sign_conventions_concrete():
    # Feature moves 5 px image-right in every video at k=1.
    tr = np.zeros((2, 2, 2))
    tr[:, 1, 0] = 5.0
    tr[:, 1, 1] = 3.0
    ang = [0.0, 90.0]
    assert np.allclose(fuse(tr, ang, **LS).xyz_px[1], [5, 5, 3])
    assert np.allclose(fuse(tr, ang, x_sign=-1, **LS).xyz_px[1], [-5, -5, 3])  # image-left is +x
    assert np.allclose(fuse(tr, ang, flip_y=True, **LS).xyz_px[1], [5, -5, 3])
    mu = 0.25          # dead zone: 5 px off each plane is inside h = 14.6 px (default) -> no pull at all
    assert np.allclose(fuse(tr, ang, smoothing=0.0, mu=mu, closed=False).xyz_px[1], [5, 5, 3])
    # h = 2 px: both offsets exceed it; each pulled toward +-h, not toward 0: x = (5 + 2 mu) / (1 + mu)
    r = fuse(tr, ang, smoothing=0.0, mu=mu, closed=False, half_extent_px=2.0)
    assert np.allclose(r.xyz_px[1], [(5 + 2 * mu) / (1 + mu)] * 2 + [3]) and r.pull_iterations == 1


def test_partial_and_degenerate():
    xyz = truth(30)
    full = project(xyz, ANGLES)
    nan = np.full_like(full[0], np.nan)

    # one view: the in-plane point u a (the out-of-plane term, or minimum norm with mu = 0)
    for kw in (LS, dict(smoothing=0.0, closed=False)):
        only0 = fuse(full[:1], ANGLES[:1], **kw)
        np.testing.assert_allclose(only0.xyz_px[:, 0], xyz[:, 0], atol=1e-9)
        np.testing.assert_allclose(only0.xyz_px[:, 2], xyz[:, 2], atol=1e-9)
        np.testing.assert_allclose(only0.xyz_px[:, 1], 0, atol=1e-9)
        assert np.allclose(only0.lateral_residual_px[:, 1:], 0)

    tr90 = project(xyz, [90.0])
    only90 = fuse(tr90, [90.0], **LS)
    np.testing.assert_allclose(only90.xyz_px[:, 0], 0, atol=1e-9)
    np.testing.assert_allclose(only90.xyz_px[:, 1], xyz[:, 1], atol=1e-9)

    # 0 and 180 are collinear: x known (opposite image signs), y minimum norm 0
    a = np.array([0.0, 180.0])
    r = fuse(project(xyz, a), a, **LS)
    np.testing.assert_allclose(r.xyz_px[:, 0], xyz[:, 0], atol=1e-9)
    np.testing.assert_allclose(r.xyz_px[:, 1], 0, atol=1e-9)

    # single oblique view: u along its axis, z still known
    r = fuse(project(xyz, [40.0]), [40.0], **LS)
    u = xyz[:, 0] * np.cos(np.radians(40)) + xyz[:, 1] * np.sin(np.radians(40))
    np.testing.assert_allclose(r.xyz_px[:, :2], np.outer(u, [np.cos(np.radians(40)), np.sin(np.radians(40))]),
                               atol=1e-9)
    np.testing.assert_allclose(r.xyz_px[:, 2], xyz[:, 2], atol=1e-9)

    # video without k=0 contributes nothing; per-frame gaps reduce n_views
    tr = full.copy()
    tr[3] = nan
    tr[3, 5:] = full[3, 5:]
    tr[4, 10:12] = np.nan
    r = fuse(tr, ANGLES, **LS)
    assert not r.used[3] and np.isnan(r.lateral_rms_px[3])
    assert r.n_views[10] == 7 and r.n_views[0] == 8
    np.testing.assert_allclose(r.xyz_px, xyz, atol=1e-9)

    # nothing at all
    r = fuse(np.full((2, 5, 2), np.nan), [0.0, 90.0])
    assert np.isnan(r.xyz_px).all() and np.isnan(r.overall_depth_rms_px)


def test_interpolate_track():
    clicks = {0: (0.0, 10.0), 4: (8.0, 2.0), 6: (10.0, 0.0)}
    t = interpolate_track(clicks, 9)
    np.testing.assert_allclose(t[:7, 0], [0, 2, 4, 6, 8, 9, 10])
    np.testing.assert_allclose(t[:7, 1], [10, 8, 6, 4, 2, 1, 0])
    assert np.isnan(t[7:]).all()
    assert np.isnan(interpolate_track({}, 3)).all()
    assert np.isnan(interpolate_track({5: (1, 1)}, 3)).all()  # out-of-range knot ignored


def _session_with_clicks(xyz, angles, stride, drop=()):
    L = len(xyz)
    s = Session(videos=[VideoEntry(path=f"/v/{int(a):03d}.mp4", angle_deg=a, start=3 + i,
                                   frame_count=3 + i + L + i, fps=30.0)
                        for i, a in enumerate(angles)])
    s.set_stride(stride)
    s.x_positive = "left"
    assert s.common_length() == L
    tr = project(xyz, angles, x_sign=-1)
    for i in range(len(angles)):
        if i in drop:
            continue
        for k in s.required_indices():
            s.set_click(i, k, *tr[i, k])
    return s


def test_fuse_session_stride_piecewise_linear():
    # Trajectory linear between required indices -> stride interpolation is exact.
    L, stride = 23, 5
    s0 = Session(videos=[VideoEntry("/a", start=0, frame_count=L)], stride=stride)
    req = s0.required_indices()
    assert req == [0, 5, 10, 15, 20, 22]
    rng = np.random.default_rng(1)
    knots = rng.normal(0, 10, (len(req), 3))
    knots[0] = 0
    xyz = np.column_stack([np.interp(np.arange(L), req, knots[:, d]) for d in range(3)])
    s = _session_with_clicks(xyz, ANGLES, stride)
    r = fuse_session(s, **LS)
    np.testing.assert_allclose(r.xyz_px, xyz, atol=1e-9)
    assert r.fps == 30.0 and r.xyz_mm is None


def test_fuse_session_excludes_incomplete():
    xyz = truth(20)
    s = _session_with_clicks(xyz, ANGLES, 3, drop=(1,))
    s.set_click(2, 3, 0, 0)       # off by a lot, but video 2 stays complete
    s.remove_click(5, 6)          # video 5 now incomplete
    r = fuse_session(s)
    assert list(np.flatnonzero(~r.used)) == [1, 5]
    assert np.isnan(r.tracks_px[5]).all()
    r2 = fuse_session(s, include_incomplete=True)
    assert r2.used[5] and not r2.used[1]
    assert r.lateral_rms_px[2] > 1  # the bad click shows up in QA
    assert np.isfinite(r.xyz_px).all() and np.isfinite(r2.xyz_px).all()
