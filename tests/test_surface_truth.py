"""Independent ground truth for skin.py / surface.py / the surface part of session.py.

The phantom is derived from the specification, not from the implementation: an analytic skin z = f(x, y, t)
in mm (+z deeper), projected into each video's pixels with
    px = ox + x_sign (p . a_i) / m,   py = oy + z / m,   a_i = (cos t_i, +-sin t_i)  (- with flip_y)
and compared voxel by voxel with tensor[ix, iy, iz] = c_above where z_mm[iz] < f(x_mm[ix], y_mm[iy]).
The three defects it first exposed (ray check missing odd azimuths, tracker reach, backward re-track) are fixed.
"""
import itertools
import json
import math

import cv2
import numpy as np
import pytest

from pigmotion import skin, surface
from pigmotion.session import ScaleCalibration, Session, SkinSettings, VideoEntry, VolumeSettings

C_ABOVE, C_BELOW = 1482.5, 1561.25          # exactly representable in float32
COMBOS = list(itertools.product(("right", "left"), (False, True)))


# -- phantom ---------------------------------------------------------------------
def f_curved(x, y, t=0.0):
    """Asymmetric in x and in y, curved, breathing with t (period 8 steps)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    breath = 3.0 * math.sin(2 * math.pi * t / 8.0)
    return (-62.3 + 0.18 * x - 0.07 * y + 0.0016 * x * x + 0.0009 * y * y + 0.0007 * x * y
            + breath * (1 + 0.01 * x - 0.005 * y))


def f_plane(x, y, t=0.0):
    """Tilted plane; never exactly on a voxel centre for a 1 mm grid (no ties)."""
    return -60.37 + 0.2 * np.asarray(x, float) - 0.1 * np.asarray(y, float)


def flat(z0):
    return lambda x, y, t=0.0: z0 + 0.0 * np.asarray(x, float) + 0.0 * np.asarray(y, float)


def axis_of(theta_deg, flip_y):
    t = math.radians(theta_deg)
    return math.cos(t), (-1.0 if flip_y else 1.0) * math.sin(t)


def line_px(f, theta_deg, t, *, x_positive, flip_y, m, origin, r_lo, r_hi, step_mm):
    ax, ay = axis_of(theta_deg, flip_y)
    xs = -1.0 if x_positive == "left" else 1.0
    r = np.linspace(r_lo, r_hi, int(round((r_hi - r_lo) / step_mm)) + 1)
    return list(zip((origin[0] + xs * r / m).tolist(), (origin[1] + f(r * ax, r * ay, t) / m).tolist()))


def make_session(angles, *, x_positive="right", flip_y=False, m=0.25, origin=(273.0, 430.0), n_frames=6,
                 starts=None, frame_counts=None, fps=30.0):
    """No video files: frame counts and starts only. Origin column 273 is not an image centre."""
    starts = starts or [3 + 2 * i for i in range(len(angles))]
    frame_counts = frame_counts or [s + n_frames for s in starts]
    s = Session(videos=[VideoEntry(path=f"/nowhere/{i}_{int(a):03d}.mp4", angle_deg=float(a), frame_count=fc, fps=fps)
                        for i, (a, fc) in enumerate(zip(angles, frame_counts))], workflow="surface")
    for i, st in enumerate(starts):
        s.set_start(i, st)
    s.x_positive, s.flip_y = x_positive, flip_y
    s.scale = ScaleCalibration(p1=(10.0, 20.0), p2=(210.0, 20.0), mm=200.0 * m)
    s.set_origin(origin)
    s.volume.c_above_m_s, s.volume.c_below_m_s = C_ABOVE, C_BELOW
    return s


def fill(s, f, ks, *, r_lo=-45.0, r_hi=50.0, step_mm=1.0, videos=None):
    for i, v in enumerate(s.videos):
        if videos is None or i in videos:
            for k in ks:
                s.set_profile(i, k, line_px(f, v.angle_deg, float(k), x_positive=s.x_positive, flip_y=s.flip_y,
                                            m=s.scale.mm_per_px, origin=s.origin, r_lo=r_lo, r_hi=r_hi,
                                            step_mm=step_mm))


def truth(f, t, res):
    X, Y = np.meshgrid(res.x_mm, res.y_mm, indexing="ij")
    zs = f(X, Y, t)
    vol = np.where(res.z_mm[None, None, :] < zs[:, :, None], np.float32(C_ABOVE), np.float32(C_BELOW))
    return vol, zs, X, Y


def idx(axis, value):
    j = np.flatnonzero(np.isclose(axis, value))
    assert j.size == 1
    return int(j[0])


# -- 1. end-to-end truth, conventions --------------------------------------------------
ANGLE_SETS = {
    "uniform20": ([0, 20, 40, 60, 80, 100, 120, 140, 160], 0.20),      # (angles, max |dz| mm inside rho <= 40)
    "nonuniform": ([0, 25, 40, 95, 150], 1.30),
    "beyond180": ([10, 200, 245, 300, 330], 0.90),
}


@pytest.mark.parametrize("name", ANGLE_SETS)
@pytest.mark.parametrize("x_positive,flip_y", COMBOS)
def test_tensor_matches_analytic_surface(name, x_positive, flip_y):
    angles, tol = ANGLE_SETS[name]
    s = make_session(angles, x_positive=x_positive, flip_y=flip_y)
    fill(s, f_curved, [0, 2])
    s.volume.half_width_mm, s.volume.below_mm = 40.0, 6.0
    res = surface.build(s)
    assert list(res.frames) == [0, 2] and res.shape == (81, 81, 149)
    for j, k in enumerate(res.frames):
        vol = res.volume(j)
        tv, zs, X, Y = truth(f_curved, float(k), res)
        h = res.height_mm[j].astype(float)
        assert vol.dtype == np.float32 and set(np.unique(vol)) == {np.float32(C_ABOVE), np.float32(C_BELOW)}
        bad = vol != tv
        # a voxel can only be wrong between the built and the true surface
        Z = np.broadcast_to(res.z_mm[None, None, :], vol.shape)
        lo, hi = np.minimum(h, zs)[:, :, None] - 1e-4, np.maximum(h, zs)[:, :, None] + 1e-4
        assert ((Z >= lo) & (Z <= hi))[bad].all()
        inside = np.hypot(X, Y) <= 40.0
        assert np.abs(h - zs)[inside].max() < tol          # azimuthal interpolation error only
        assert bad.mean() < 0.002
        assert np.isnan(res.axis_mismatch_mm[j]) or res.axis_mismatch_mm[j] < 1e-9


def test_same_world_surface_same_tensor_in_all_conventions():
    """flip_y mirrors the planes, so its sessions get the negated angles: same world planes, same lines."""
    angles = [0, 25, 40, 95, 150, 200]
    out = {}
    for xp, fy in COMBOS:
        s = make_session([(-a) % 360 if fy else a for a in angles], x_positive=xp, flip_y=fy)
        fill(s, f_curved, [1], r_lo=-48, r_hi=48)
        s.volume.half_width_mm = 30.0
        res = surface.build(s)
        out[xp, fy] = res.volume(0), res.height_mm[0]
    v0, h0 = out["right", False]
    for v, h in out.values():
        assert np.array_equal(v, v0)
        assert np.abs(h - h0).max() < 1e-4


@pytest.mark.parametrize("x_positive,flip_y", COMBOS)
def test_planar_surface_exact_on_measured_planes(x_positive, flip_y):
    s = make_session([0, 45, 90, 135], x_positive=x_positive, flip_y=flip_y)
    fill(s, f_plane, [0], r_lo=-60, r_hi=60, step_mm=7.0)
    s.volume.half_width_mm = 40.0
    res = surface.build(s)
    tv, zs, X, Y = truth(f_plane, 0.0, res)
    on = (X == 0) | (Y == 0) | (X == Y) | (X == -Y)        # the four measured planes, whatever flip_y
    bad = (res.volume(0) != tv).any(axis=2)
    assert on.sum() == 321 and not (bad & on).any()
    assert np.abs(res.height_mm[0] - zs)[on].max() < 1e-4
    assert res.measured.all()
    # off the planes: linear-in-azimuth error of a tilt, <= |grad| rho dphi^2 / 8
    bound = math.hypot(0.2, 0.1) * np.hypot(X, Y) * math.radians(45) ** 2 / 8
    assert (np.abs(res.height_mm[0] - zs) <= bound + 1e-4).all()


@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("x_positive,flip_y", COMBOS)
def test_axis_order_and_z_sign(along, x_positive, flip_y):
    """Skin 25 mm deeper on the + side of one world axis only: tensor[ix, iy, iz], +z deeper, water above."""
    def f(x, y, t=0.0):
        u = np.asarray(x if along == "x" else y, float)
        return -70.0 + 25.0 * np.clip((u - 5.0) / 10.0, 0, 1) + 0.0 * np.asarray(y if along == "x" else x, float)
    s = make_session([0, 30, 60, 90, 120, 150], x_positive=x_positive, flip_y=flip_y)
    fill(s, f, [0], r_lo=-50, r_hi=50, step_mm=0.5)
    s.volume.half_width_mm, s.volume.below_mm = 30.0, 10.0
    res = surface.build(s)
    vol = res.volume(0)
    assert res.z_mm[0] == -142.0 and res.z_mm[-1] == 10.0 and np.all(np.diff(res.z_mm) > 0)
    p, n, o, z = idx(res.x_mm, 30), idx(res.x_mm, -30), idx(res.x_mm, 0), idx(res.z_mm, -55)
    plus, minus = (vol[p, o, z], vol[n, o, z]) if along == "x" else (vol[o, p, z], vol[o, n, z])
    assert plus == np.float32(C_ABOVE)      # z = -55 is above the skin (-45) on the + side: water
    assert minus == np.float32(C_BELOW)     # and below it (-70) on the - side: tissue
    assert (vol[:, :, 0] == np.float32(C_ABOVE)).all() and (vol[:, :, -1] == np.float32(C_BELOW)).all()
    assert res.height_mm[0][p, o] == pytest.approx(-45.0 if along == "x" else -70.0, abs=1e-3)
    assert res.height_mm[0][o, p] == pytest.approx(-70.0 if along == "x" else -45.0, abs=1e-3)


# -- 2. detector in the loop -------------------------------------------------------------
W, H, M = 560, 420, 0.3
ORIGIN = (250.0, 330.0)                      # image centre column is 280
APEX_Y, HALF_ANGLE, R_FACE, R_MAX = -40.0, math.radians(38.0), 62.0, 452.0


def truth_py(f, theta, t, xs_px, x_positive, flip_y):
    ax, ay = axis_of(theta, flip_y)
    r = (-1.0 if x_positive == "left" else 1.0) * (np.asarray(xs_px, float) - ORIGIN[0]) * M
    return ORIGIN[1] + f(r * ax, r * ay, t) / M


def render(f, theta, t, x_positive="right", flip_y=False, seed=0, clutter=True):
    """B-mode-like frame: sector, dark standoff, speckled tissue with a bright skin layer and a deeper fascia
    line, probe-face arc, a thin reverberation above the skin, text strokes, grey bar and ticks."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    xc, yc = xx + 0.5, yy + 0.5                              # pixel centres (README: continuous coordinates)
    depth = yc - truth_py(f, theta, t, xc[0], x_positive, flip_y)[None, :]
    rad = np.hypot(xc - ORIGIN[0], yc - APEX_Y)
    sector = (np.abs(np.arctan2(xc - ORIGIN[0], yc - APEX_Y)) <= HALF_ANGLE) & (rad >= R_FACE) & (rad <= R_MAX)
    speckle = cv2.GaussianBlur(rng.rayleigh(1.0, (H, W)) / 1.2533, (0, 0), 1.0)
    tissue = 95.0 * speckle * np.exp(-np.clip(depth, 0, None) / 600.0)
    tissue += 90.0 * speckle * np.exp(-0.5 * ((depth - 5.0) / 4.0) ** 2)
    tissue += 40.0 * speckle * np.exp(-0.5 * ((depth - 70.0) / 5.0) ** 2)
    img = np.where(depth >= 0, tissue, 5.0 + 3.0 * rng.standard_normal((H, W)))
    if clutter:
        img = np.where((rad >= R_FACE) & (rad < R_FACE + 4), 210.0, img)
        rev = (np.abs(yc - 0.55 * (yc - depth)) < 1.5) & (np.abs(xc - ORIGIN[0] - 20) < 60)
        img = np.where(rev, 150.0 * speckle + 40, img)
    img = np.where(sector, img, 0.0)
    if clutter:
        img[8:20, 10:120:7] = 230.0
        img[8:20:5, 10:120] = 230.0
        img[60:360, W - 22:W - 12] = np.linspace(255, 0, 300)[:, None]
        for y in range(40, 400, 30):
            img[y:y + 2, W - 40:W - 26] = 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def sector_x_range(f, theta, t, x_positive, flip_y):
    xs = np.arange(W) + 0.5
    ok = np.abs(np.arctan2(xs - ORIGIN[0], truth_py(f, theta, t, xs, x_positive, flip_y) - APEX_Y)) <= HALF_ANGLE
    return xs[ok].min(), xs[ok].max()


@pytest.mark.parametrize("x_positive,flip_y", [("right", False), ("left", True)])
def test_detector_in_the_loop(x_positive, flip_y):
    """track_skin on rendered frames of the breathing surface -> session -> surface, error in mm.
    Measured when written: line rms 0.69 px (0.21 mm), +0.54 px mean (deep), <= 1 px away from the ends;
    surface rms 0.22-0.28 mm, max 1.5 mm over the measured columns (ideal lines: rms 0.10, max 0.45)."""
    angles, ks = [0, 30, 60, 90, 120, 150], list(range(5))
    s = make_session(angles, x_positive=x_positive, flip_y=flip_y, m=M, origin=ORIGIN, n_frames=len(ks))
    errs, interior, overhang = [], [], []
    for i, th in enumerate(angles):
        out = skin.track_skin(lambda k: render(f_curved, th, float(k), x_positive, flip_y, seed=1000 * i + k), ks)
        assert sorted(out) == ks
        for k in ks:
            p = np.array(out[k])
            assert np.all(np.diff(p[:, 0]) > 0)
            xs = np.arange(math.ceil(p[0, 0]), math.floor(p[-1, 0]) + 1.0)
            e = skin.profile_y(out[k], xs) - truth_py(f_curved, th, float(k), xs, x_positive, flip_y)
            lo, hi = sector_x_range(f_curved, th, float(k), x_positive, flip_y)
            errs.append(e)
            interior.append(e[(xs >= lo + 12) & (xs <= hi - 12)])
            overhang += [lo - p[0, 0], p[-1, 0] - hi]
            s.set_profile(i, k, out[k])
    e, ei = np.concatenate(errs), np.concatenate(interior)
    assert np.sqrt((e ** 2).mean()) < 1.2 and abs(e.mean()) < 1.0
    assert np.abs(ei).max() < 2.5
    # the line runs up to ~1.5 grid columns past the sector edge, where there is no image (measured: <= 9.5 px,
    # and that is where the 3-5 px errors are); it must at least cover the sector
    assert -3 < min(overhang) and max(overhang) < 12
    s.volume.aperture_mm = 100.0
    res = surface.build(s)
    assert list(res.frames) == ks and res.coverage_ok.all() and res.axis_mismatch_mm.max() < 0.5
    assert 33.0 < res.measured_radius_mm.min() < 40.0          # sector half-width at the skin ~38 mm
    for j, k in enumerate(ks):
        tv, zs, X, Y = truth(f_curved, float(k), res)
        d = (res.height_mm[j] - zs)[res.measured[j]]
        assert np.sqrt((d ** 2).mean()) < 0.4 and np.abs(d).max() < 2.5
        assert (res.volume(j) != tv).mean() < 0.004
    # the surface moved: steps differ by the breath (3 sin(2 pi k / 8) mm at the axis)
    o = idx(res.x_mm, 0)
    assert res.height_mm[2, o, o] - res.height_mm[0, o, o] == pytest.approx(3.0, abs=0.5)


def test_detector_ignores_clutter_and_shadow_and_tracks():
    img = render(f_curved, 30, 0.0, seed=3)
    base = skin.detect_skin(img)
    assert base == skin.detect_skin(render(f_curved, 30, 0.0, seed=3, clutter=False))
    assert base == skin.detect_skin(np.repeat(img[:, :, None], 3, axis=2))
    sh = img.copy()
    sh[:, 300:380] = (sh[:, 300:380] * 0.05).astype(np.uint8)          # 80 px acoustic shadow
    p = skin.detect_skin(sh)
    xs = np.arange(300.0, 380.0)
    assert np.abs(skin.profile_y(p, xs) - truth_py(f_curved, 30, 0.0, xs, "right", False)).max() < 2.5
    blank = np.zeros_like(img)
    assert skin.detect_skin(blank) is None
    assert skin.detect_skin((np.random.default_rng(0).random(img.shape) * 20).astype(np.uint8)) is None
    frames = {0: blank, 1: img, 2: blank, 3: render(f_curved, 30, 3.0, seed=5)}
    out = skin.track_skin(lambda k: frames[k], [0, 1, 2, 3])
    assert sorted(out) == [0, 1, 2, 3] and out[0] == out[1] == out[2] and out[3] != out[1]
    assert skin.track_skin(lambda k: blank, [0, 1]) == {}
    assert skin.track_skin(lambda k: blank, [0, 1], seed=base) == {0: base, 1: base}


def test_tracker_finds_a_line_anywhere_inside_band_px():
    img = render(f_curved, 30, 0.0, seed=3)
    base = skin.detect_skin(img)
    for off in (10, -10, 30, -30):
        p = skin.detect_skin(img, prior=[(x, y + off) for x, y in base], settings=SkinSettings(band_px=40.0))
        assert p is not None, f"prior {off} px from the skin, band_px 40"


# -- 3. time steps -------------------------------------------------------------------------
def test_one_height_map_per_time_step():
    s = make_session([0, 60, 120], n_frames=8, starts=[3, 5, 7], frame_counts=[11, 13, 13], fps=25.0)
    assert s.common_length() == 6
    fill(s, f_curved, range(6), r_lo=-48, r_hi=48)
    s.volume.half_width_mm = 30.0
    res = surface.build(s)
    assert list(res.frames) == [0, 1, 2, 3, 4, 5] and res.fps == 25.0
    assert np.allclose(res.t_s, np.arange(6) / 25.0)
    assert res.height_mm.shape == (6, 61, 61) and list(res.n_views) == [3] * 6
    o = idx(res.x_mm, 0)
    for j, k in enumerate(res.frames):
        tv, zs, X, Y = truth(f_curved, float(k), res)
        assert np.abs(res.height_mm[j] - zs).max() < 1.3        # 60 deg spacing
        assert res.height_mm[j, o, o] == pytest.approx(f_curved(0, 0, k), abs=1e-4)
        assert np.array_equal(surface.volume(res, int(k)), res.volume(j))
        assert (res.volume(j) != tv).mean() < 0.006
    # the breath: axis heights follow -62.3 + 3 sin(2 pi k / 8); steps 0 and 4 coincide, 2 is deepest
    assert np.array_equal(res.volume(0), res.volume(4))
    assert (res.volume(2) != res.volume(0)).sum() > 61 * 61 * 2


def test_steps_with_missing_lines_and_short_videos():
    """End frames on: L = longest breath (8); video 2's file ends after 4 slices."""
    s = make_session([0, 60, 120], starts=[3, 5, 7], frame_counts=[40, 40, 11])
    s.use_end_frames = True
    for i, e in enumerate([10, 10, 10]):
        s.set_end(i, e)
    assert s.common_length() == 8 and [s.data_length(i) for i in range(3)] == [8, 8, 4]
    with pytest.raises(IndexError):
        s.set_profile(2, 4, [(0, 0), (1, 1)])
    for i in range(3):
        fill(s, f_curved, range(s.data_length(i)), r_lo=-48, r_hi=48, videos=[i])
    for i in (0, 1):
        s.remove_profile(i, 2)          # k = 2: video 2 only
        s.remove_profile(i, 5)          # k = 5: nobody
    s.volume.half_width_mm = 30.0
    res = surface.build(s)
    assert list(res.frames) == [0, 1, 2, 3, 4, 6, 7]
    assert np.allclose(res.t_s, res.frames / 30.0)
    assert list(res.n_views) == [3, 3, 1, 3, 2, 2, 2]
    assert np.isnan(res.axis_mismatch_mm[2]) and np.isfinite(res.height_mm).all()
    with pytest.raises(KeyError):
        surface.volume(res, 5)
    assert np.array_equal(res.volume(5), surface.volume(res, 6))    # the method takes a position, not k
    with pytest.raises(ValueError):
        surface.build(s, ks=[0, 5])
    assert any("without a skin line" in p for p in s.problems())
    # fewer views = a worse surface for that step (nothing but n_views says so): measured 6.5 mm vs 1.0 mm
    err = [np.abs(res.height_mm[j] - truth(f_curved, float(k), res)[1]).max() for j, k in enumerate(res.frames)]
    assert err[0] < 1.3 and err[2] > 3.0
    sub = surface.build(s, ks=[4, 1])
    assert list(sub.frames) == [4, 1] and np.array_equal(sub.height_mm[0], res.height_mm[4])
    for v, f in zip(s.videos, (30.0, 25.0, 60.0)):
        v.fps = f
    assert surface.build(s).fps == 30.0             # median


# -- 4. edge hold, measured mask ---------------------------------------------------------------
def test_edge_hold_and_measured_mask():
    s = make_session([0, 45, 90, 135])
    fill(s, f_plane, [0], r_lo=-30, r_hi=30, step_mm=5)
    assert surface.measured_radius_mm(s) == pytest.approx(30.0)
    res = surface.build(s)                                   # half-width None = measured radius
    X, Y = np.meshgrid(res.x_mm, res.y_mm, indexing="ij")
    assert res.half_width_mm == pytest.approx(30.0) and res.x_mm[0] == -30.0 and res.x_mm[-1] == 30.0
    assert np.array_equal(res.measured[0], np.hypot(X, Y) <= 30 + 1e-9)     # square grid: the corners are held
    s.volume.half_width_mm = 50.0
    res = surface.build(s)
    X, Y = np.meshgrid(res.x_mm, res.y_mm, indexing="ij")
    rho, phi = np.hypot(X, Y), np.arctan2(Y, X)
    assert res.x_mm[-1] == 50.0 and np.array_equal(res.measured[0], rho <= 30 + 1e-9)
    assert res.summary()["edge_held"] is True
    # beyond a measured line: its end height, on both sides
    o = idx(res.y_mm, 0)
    assert np.allclose(res.height_mm[0][res.x_mm >= 30, o], f_plane(30, 0), atol=1e-4)
    assert np.allclose(res.height_mm[0][res.x_mm <= -30, o], f_plane(-30, 0), atol=1e-4)
    assert np.allclose(res.height_mm[0][o, res.y_mm >= 30], f_plane(0, 30), atol=1e-4)
    # everywhere outside: the surface at (30, phi), i.e. constant along rays from the axis
    rim, _ = surface.height_map(s, 0, [0.0], [0.0])          # API smoke: single point
    out = rho > 30
    xr, yr = 30 * np.cos(phi[out]), 30 * np.sin(phi[out])
    held = np.array([surface.height_map(s, 0, [a], [b])[0][0, 0] for a, b in zip(xr, yr)])
    assert np.abs(res.height_mm[0][out] - held).max() < 1e-3
    tv, zs, *_ = truth(f_plane, 0.0, res)
    assert np.abs(res.height_mm[0] - zs)[~out].max() < 0.6


def test_lines_that_do_not_reach_the_axis():
    s = make_session([0, 90])
    fill(s, f_plane, [0], r_lo=6, r_hi=35, videos=[0])        # +x side only, from 6 mm
    fill(s, f_plane, [0], r_lo=-40, r_hi=-8, videos=[1])      # -y side only, from 8 mm
    s.volume.half_width_mm, s.volume.aperture_mm = 30.0, 60.0
    res = surface.build(s)
    o = idx(res.x_mm, 0)
    h, meas = res.height_mm[0], res.measured[0]
    assert np.isfinite(h).all() and np.isnan(res.axis_mismatch_mm[0])
    assert np.allclose(h[o:o + 7, o], f_plane(6, 0), atol=1e-4) and not meas[o:o + 6, o].any() and meas[o + 6, o]
    assert np.allclose(h[o, o - 8:o], f_plane(0, -8), atol=1e-4) and not meas[o, o - 7:o + 1].any() and meas[o, o - 8]
    assert h[o + 20, o] == pytest.approx(f_plane(20, 0), abs=1e-4)
    cov = surface.coverage(s, 0)
    assert not cov.ok and cov.hole_mm == pytest.approx(8.0) and not res.coverage_ok[0]


def test_single_video():
    a = np.array(axis_of(30, False))
    s = make_session([30])
    fill(s, f_plane, [0], r_lo=-40, r_hi=40, step_mm=5)
    s.volume.half_width_mm = 25.0
    res = surface.build(s)
    X, Y = np.meshgrid(res.x_mm, res.y_mm, indexing="ij")
    r_in = X * a[0] + Y * a[1]
    on = np.abs(-X * a[1] + Y * a[0]) < 1e-9
    assert list(res.n_views) == [1] and np.isfinite(res.height_mm).all()
    assert np.abs(res.height_mm[0] - f_plane(r_in * a[0], r_in * a[1]))[on].max() < 1e-4     # exact on its plane
    # off the plane the two halves are blended in azimuth (not extruded): perpendicular = their mean
    rho = np.hypot(X, Y)
    perp = np.abs(r_in) < 1e-9
    mean = 0.5 * (f_plane(rho * a[0], rho * a[1]) + f_plane(-rho * a[0], -rho * a[1]))
    assert np.abs(res.height_mm[0] - mean)[perp].max() < 1e-4
    one = make_session([30])
    fill(one, f_plane, [0], r_lo=0, r_hi=40, step_mm=5)      # one half only: surface of revolution
    one.volume.half_width_mm = 25.0
    r1 = surface.build(one)
    assert np.abs(r1.height_mm[0] - f_plane(rho * a[0], rho * a[1])).max() < 1e-4


def test_duplicate_planes_merge():
    """20 and 200 deg are the same plane seen mirrored; 20 and 380 the same view."""
    ref = make_session([20])
    fill(ref, f_plane, [0], r_lo=-40, r_hi=40, step_mm=5)
    ref.volume.half_width_mm = 25.0
    want = surface.build(ref).height_mm
    for pair in ([20, 200], [20, 380], [20, 20]):
        s = make_session(pair)
        fill(s, f_plane, [0], r_lo=-40, r_hi=40, step_mm=5)
        s.volume.half_width_mm = 25.0
        res = surface.build(s)
        assert np.abs(res.height_mm - want).max() < 1e-4 and res.axis_mismatch_mm[0] < 1e-9
    s = make_session([20, 200])
    fill(s, f_plane, [0], r_lo=-40, r_hi=40, step_mm=5, videos=[0])
    fill(s, lambda x, y, t=0: f_plane(x, y) + 2.0, [0], r_lo=-40, r_hi=40, step_mm=5, videos=[1])
    s.volume.half_width_mm = 25.0
    res = surface.build(s)
    assert np.abs(res.height_mm - (want + 1.0)).max() < 1e-4 and res.axis_mismatch_mm[0] == pytest.approx(2.0)


# -- 5. ray check ----------------------------------------------------------------------------------
R, D = 142.0, 100.0
ALPHA = math.asin(D / 2 / R)


@pytest.mark.parametrize("z0", [-20.0, -60.0, -100.0])
def test_ray_check_flat_skin(z0):
    cross = abs(z0) * math.tan(ALPHA)                         # -60 -> 22.572 mm
    for d in (-0.5, -0.05, 0.05, 0.5):
        s = make_session([0, 40, 80, 120, 160])
        fill(s, flat(z0), [0], r_lo=-(cross + d), r_hi=cross + d, step_mm=(cross + d) / 7)
        s.volume.aperture_mm = D
        c = surface.coverage(s, 0)
        assert c.alpha_deg == pytest.approx(math.degrees(ALPHA))
        assert np.allclose(c.crossing_rho_mm, cross, atol=1e-6)
        assert c.ok == (d > 0) and c.margin_mm == pytest.approx(d, abs=1e-6)
        res = surface.build(s)
        assert bool(res.coverage_ok[0]) == (d > 0) and res.coverage_margin_mm[0] == pytest.approx(d, abs=1e-6)


@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("x_positive,flip_y", COMBOS)
def test_ray_check_tilted_skin(along, x_positive, flip_y):
    """z = z0 + g u: the rim ray rho = -z tan(alpha) meets it at rho = -z0 / (cot(alpha) + g cos(phi - phi_u));
    worst where the skin comes toward the array: the -u side."""
    g, z0 = 0.3, -60.0
    phi_u = 0.0 if along == "x" else 90.0
    f = lambda x, y, t=0.0: z0 + g * np.asarray(x if along == "x" else y, float) + 0.0 * np.asarray(x, float)
    s = make_session([0, 30, 60, 90, 120, 150], x_positive=x_positive, flip_y=flip_y)
    fill(s, f, [0], r_lo=-26, r_hi=26, step_mm=2)
    s.volume.aperture_mm = D
    c = surface.coverage(s, 0, dphi_deg=1.0)
    want = -z0 / (1 / math.tan(ALPHA) + g * np.cos(np.radians(c.phi_deg - phi_u)))
    at_spokes = np.isin(np.round(c.phi_deg), np.arange(0, 360, 30))
    assert np.abs(c.crossing_rho_mm - want)[at_spokes].max() < 1e-6
    assert np.abs(c.crossing_rho_mm - want).max() < 0.15           # azimuthal interpolation of the tilt
    assert c.phi_worst_deg == pytest.approx(phi_u + 180.0)
    assert c.ok and c.margin_mm == pytest.approx(26 - want.max(), abs=1e-6)       # 25.444 mm crossing
    fill(s, f, [0], r_lo=-25, r_hi=25, step_mm=2.5)
    assert not surface.coverage(s, 0).ok


def test_ray_check_rim_and_limits():
    s = make_session([0, 90])
    fill(s, flat(-139.0), [0], r_lo=-60, r_hi=60, step_mm=10)      # rim at z = -R cos(alpha) = -132.9
    s.volume.aperture_mm = D
    c = surface.coverage(s, 0)
    assert c.rim_in_tissue and not c.ok
    fill(s, flat(-132.0), [0], r_lo=-60, r_hi=60, step_mm=10)
    c = surface.coverage(s, 0)
    assert c.ok and c.crossing_rho_mm[0] == pytest.approx(132 * math.tan(ALPHA), abs=1e-6)
    s.volume.aperture_mm = None
    res = surface.build(s)
    assert surface.coverage(s, 0) is None and res.coverage_ok.all() and np.isnan(res.coverage_margin_mm).all()
    for ap in (0.0, -5.0, 2 * R):
        s.volume.aperture_mm = ap
        with pytest.raises(ValueError):
            surface.coverage(s, 0)


def test_ray_check_sees_a_short_line_at_an_odd_azimuth():
    cross = 60.0 * math.tan(ALPHA)
    verdict = {}
    for ang in (44, 45):
        angles = sorted({0, 90, 135, ang})
        s = make_session(angles)
        fill(s, flat(-60.0), [0], r_lo=-40, r_hi=40, step_mm=10)
        short = cross - 0.27
        fill(s, flat(-60.0), [0], r_lo=-40, r_hi=short, step_mm=(40 + short) / 9, videos=[angles.index(ang)])
        s.volume.aperture_mm = D
        res = surface.build(s)
        verdict[ang] = bool(res.coverage_ok[0]), float(res.coverage_margin_mm[0])
    assert verdict[44][0] is False and verdict[44][1] == pytest.approx(-0.27, abs=1e-6)
    assert verdict[45][0] is False and verdict[45][1] == pytest.approx(-0.27, abs=1e-6)


# -- 6. files ---------------------------------------------------------------------------------------
def test_files_roundtrip(tmp_path):
    s = make_session([0, 25, 40, 95, 150, 200], x_positive="left", flip_y=True, n_frames=5)
    fill(s, f_curved, range(5), r_lo=-45, r_hi=48)
    s.remove_profile(0, 3)
    s.set_profile(1, 2, s.get_profile(1, 2), pinned=True)
    v = s.volume
    v.half_width_mm, v.voxel_mm, v.below_mm, v.aperture_mm = 33.0, 0.7, 4.0, 120.0
    res = surface.build(s)
    npz, js = surface.save_surface(res, s, tmp_path / "out")
    assert npz.name == "out.npz" and js.name == "out.json"
    back = surface.load_surface(npz)
    for name in ("frames", "t_s", "height_mm", "measured", "x_mm", "y_mm", "z_mm", "n_views", "coverage_ok",
                 "coverage_margin_mm", "measured_radius_mm", "angles_deg", "axis_mismatch_mm"):
        a, b = getattr(res, name), getattr(back, name)
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), name
    for name in ("c_above_m_s", "c_below_m_s", "voxel_mm", "mm_per_px", "fps", "depth_mm", "below_mm",
                 "half_width_mm", "names", "origin_px", "x_sign", "flip_y", "aperture_mm"):
        assert getattr(res, name) == getattr(back, name), name
    assert back.height_mm.dtype == np.float32 and back.c_above_m_s == C_ABOVE and back.c_below_m_s == C_BELOW
    for j, k in enumerate(res.frames):
        a, b = surface.volume(res, int(k)), surface.volume(npz, int(k))
        tv, *_ = truth(f_curved, float(k), res)
        assert a.dtype == b.dtype == np.float32 and a.shape == res.shape == (97, 97, 210)
        assert np.array_equal(a, b) and set(np.unique(b)) == {np.float32(C_ABOVE), np.float32(C_BELOW)}
        assert (b != tv).mean() < 0.003
    paths = surface.write_tensors(res, tmp_path / "t")
    assert [p.name for p in paths] == [f"sound_speed_{k:04d}.npy" for k in range(5)]
    for p, k in zip(paths, res.frames):
        a = np.load(p)
        assert a.dtype == np.float32 and np.array_equal(a, surface.volume(res, int(k)))
    assert [p.name for p in surface.write_tensors(res, tmp_path / "u", ks=[3], stem="c")] == ["c_0003.npy"]
    with pytest.raises(KeyError):
        surface.write_tensors(res, tmp_path / "w", ks=[0, 99])
    assert not list((tmp_path / "w").glob("*.npy"))

    d = json.loads(js.read_text())
    with np.load(npz, allow_pickle=False) as f:
        T, nx, ny, nz = len(f["frames"]), len(f["x_mm"]), len(f["y_mm"]), len(f["z_mm"])
        dims = {"T": T, "nx": nx, "ny": ny, "nz": nz, "V": 6, "2": 2}
        for name, words in d["arrays"].items():           # what the sidecar says each array is
            shape = tuple(dims[t.strip()] for t in words[words.index("(") + 1:words.index(")")].split(",") if t.strip())
            assert f[name].shape == shape, name
            assert ("float32" not in words or f[name].dtype == np.float32) and ("bool" not in words or f[name].dtype == bool)
    assert d["npz"] == "out.npz" and d["qa"]["tensor_shape"] == [nx, ny, nz] and d["qa"]["time_steps"] == T
    assert d["qa"]["tensor_mbytes"] == pytest.approx(nx * ny * nz * 4 / 1e6)
    c = d["conventions"]
    assert (c["x_positive"], c["x_sign"], c["flip_y"], c["reference_video"]) == ("left", -1, True, 0)
    st = d["settings"]
    assert st["volume"]["c_above_m_s"] == C_ABOVE and st["volume"]["c_below_m_s"] == C_BELOW
    assert st["origin_px"] == [273.0, 430.0] and st["mm_per_px"] == 0.25 and st["half_width_mm_used"] == 33.0
    for i, vd in enumerate(d["videos"]):
        ax, ay = axis_of(s.videos[i].angle_deg, True)
        assert vd["azimuth_deg"] == pytest.approx(math.degrees(math.atan2(ay, ax)))
        assert vd["start"] == s.videos[i].start and vd["skin_line_frames"] == (4 if i == 0 else 5)
    assert d["videos"][1]["pinned"] == [2]
    # "video frame = start + k; t_s = k / fps"
    assert np.allclose(back.t_s, back.frames / back.fps) and s.video_frame(2, 3) == s.videos[2].start + 3
    again = surface.build(Session.from_dict(d["session"], base_dir=js.parent))
    assert np.array_equal(again.height_mm, res.height_mm)


def test_session_roundtrip_and_validation(tmp_path):
    s = make_session([0, 25, 200], x_positive="left", flip_y=True)
    fill(s, f_curved, [0, 3])
    s.set_profile(1, 3, list(reversed(s.get_profile(1, 3))), pinned=True)      # any order in, sorted out
    assert s.get_profile(1, 3) == sorted(s.get_profile(1, 3)) and s.videos[1].pinned == {3}
    s.volume.aperture_mm, s.volume.half_width_mm = 90.0, 22.5
    s.save(tmp_path / "s.json")
    b = Session.load(tmp_path / "s.json")
    assert (b.origin, b.volume, b.skin, b.workflow) == (s.origin, s.volume, s.skin, "surface")
    assert all(v.profiles == w.profiles and v.pinned == w.pinned for v, w in zip(s.videos, b.videos))
    assert np.array_equal(surface.build(b).height_mm, surface.build(s).height_mm)
    for bad in ([(1, 2)], [(1, 2), (1, 3)], [(1, 2), (float("nan"), 3)], [(1, 2), (3, float("inf"))]):
        with pytest.raises(ValueError):
            s.set_profile(0, 1, bad)
    with pytest.raises(ValueError):
        s.set_origin((float("nan"), 1.0))
    for kw in (dict(voxel_mm=0), dict(c_above_m_s=-1), dict(depth_mm=float("nan")), dict(below_mm=-1),
               dict(half_width_mm=0), dict(aperture_mm=300), dict(voxel_mm=True)):
        with pytest.raises(ValueError):
            VolumeSettings(**kw).validate()
    assert s.set_start(1, s.videos[1].start + 1) >= 1 and not s.videos[1].profiles and not s.videos[1].pinned
    for what in ("origin", "scale"):
        t = make_session([0, 60])
        fill(t, f_plane, [0])
        if what == "origin":
            t.origin = None
        else:
            t.scale.mm = None
        with pytest.raises(ValueError):
            surface.build(t)


# -- 7. retrack_plan -----------------------------------------------------------------------------------
def test_retrack_plan():
    P = skin.retrack_plan
    assert P([], 5) == [(None, [0, 1, 2, 3, 4])] and P([], 0) == [] and P([3], 0) == []
    assert P([0], 5) == P([0], 5, changed=0) == [(0, [1, 2, 3, 4])]
    # "the frames after it are re-detected starting from it, up to the next pinned frame"
    assert P([1, 4, 7], 10, changed=4) == [(4, [5, 6])]
    assert P([1, 4, 7], 10, changed=7) == [(7, [8, 9])]
    assert P([2, 3], 6, changed=3) == [(3, [4, 5])]
    assert P([1, 4, 5], 10, changed=4) == [] and P([1, 4, 5], 10, changed=5) == [(5, [6, 7, 8, 9])]   # adjacent pins
    assert P([1, 9], 10, changed=9) == []                           # pin at the last frame, not the first pin
    assert P([1, 4, 7], 10, changed=5) == [(4, [5, 6])]             # an unpinned frame: its own segment
    assert P([1, 7], 10, changed=4) == [(3, [4, 5, 6])]             # 4 just unpinned: from frame 3's line, never earlier
    assert P([], 10, changed=4) == [(3, [4, 5, 6, 7, 8, 9])]
    assert P(range(4), 4) == [] and P([7, 1, 7, 4], 10) == P([1, 4, 7], 10)
    assert P([-1, 12, 3], 10) == P([3], 10) and P([3], 10, changed=12) == []
    full = P([1, 4, 7], 10)
    seen = [k for _, fr in full for k in fr]
    assert sorted(seen) == [0, 2, 3, 5, 6, 8, 9]                    # every unpinned frame once, no pinned frame
    for seed, fr in full:                                           # forward from the seed (lead-in: from frame 0)
        assert fr[0] == (0 if seed is None else seed + 1) and all(b - a == 1 for a, b in zip(fr, fr[1:]))


def test_retrack_edit_only_touches_later_frames():
    P = skin.retrack_plan
    assert P([2], 6, changed=2) == [(2, [3, 4, 5])]
    assert P([4], 5, changed=4) == []
    assert P([1, 4, 7], 10, changed=1) == [(1, [2, 3])]


# -- 8. robustness -----------------------------------------------------------------------------------
@pytest.mark.parametrize("d,hw,depth,below", [(1.0, 40.0, 142.0, 0.0), (0.7, 33.0, 142.0, 5.0), (0.3, 10.0, 142.0, 1.0),
                                              (3.0, 40.0, 142.0, 10.0), (0.45, 20.2, 100.0, 0.2), (1.0, None, 142.0, 0.0)])
def test_grid(d, hw, depth, below):
    s = make_session([0, 60, 120])
    fill(s, f_curved, [0, 1], r_lo=-33.3, r_hi=41.0)
    v = s.volume
    v.voxel_mm, v.half_width_mm, v.depth_mm, v.below_mm = d, hw, depth, below
    x, y, z = surface.grid(s)
    res = surface.build(s, ks=[1])
    assert np.array_equal(x, res.x_mm) and np.array_equal(y, res.y_mm) and np.array_equal(z, res.z_mm)
    half = 33.3 if hw is None else hw
    assert res.half_width_mm == pytest.approx(half)
    for a in (x, y, z):                                       # voxel centres = integer multiples of d
        assert np.abs(a / d - np.round(a / d)).max() < 1e-9 and np.allclose(np.diff(a), d)
        assert np.isclose(a, 0).sum() == 1
    assert np.allclose(x, -x[::-1]) and np.array_equal(x, y)
    assert half - 1e-9 <= x[-1] < half + d                                    # covers the half-width
    assert abs(-z[0] - depth) <= d / 2 + 1e-9 and abs(z[-1] - below) <= d / 2 + 1e-9   # to the nearest voxel
    vol = res.volume(0)
    assert vol.shape == (len(x), len(y), len(z)) and vol.dtype == np.float32
    assert np.isfinite(res.height_mm).all() and np.isfinite(vol).all()
    tv, zs, *_ = truth(f_curved, 1.0, res)
    assert ((vol != tv).sum(axis=2) <= np.ceil(np.abs(res.height_mm[0] - zs) / d) + 1).all()


def test_skin_deeper_than_the_origin():
    f = lambda x, y, t=0.0: -5.0 + 0.5 * np.asarray(x, float) + 0.1 * np.asarray(y, float)
    s = make_session([0, 45, 90, 135])
    fill(s, f, [0], r_lo=-40, r_hi=40, step_mm=5)
    s.volume.half_width_mm = 30.0
    res = surface.build(s)                                    # z stops at the origin: +x columns are all water
    vol = res.volume(0)
    tv, zs, X, Y = truth(f, 0.0, res)
    assert res.height_mm.max() > 10 and np.isfinite(res.height_mm).all()
    water = (vol == np.float32(C_ABOVE)).all(axis=2)
    assert np.array_equal(water, res.height_mm[0] > 0) and water.sum() > 1000
    on = (X == 0) | (Y == 0) | (X == Y) | (X == -Y)
    assert not (vol != tv).any(axis=2)[on & (np.hypot(X, Y) <= 40)].any()
    s.volume.below_mm = 20.0
    deep = surface.build(s)
    assert (deep.volume(0)[:, :, -1] == np.float32(C_BELOW)).all()
    assert np.array_equal(deep.volume(0)[:, :, :vol.shape[2]], vol)
    s.volume.aperture_mm = 80.0
    c = surface.coverage(s, 0)
    assert c.ok and np.isfinite(c.crossing_rho_mm).all() and np.isfinite(c.margin_mm)


def test_cancel_and_progress():
    s = make_session([0, 60, 120])
    fill(s, f_curved, [0, 1, 2])
    calls = []
    assert surface.build(s, cancel=lambda: True) is None
    assert surface.build(s, progress=lambda a, b: calls.append((a, b))) is not None and calls == [(1, 3), (2, 3), (3, 3)]
