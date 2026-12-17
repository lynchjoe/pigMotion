"""Skin surface and sound-speed volume from analytic surfaces sampled as skin lines at several probe angles."""
import json
import math

import numpy as np
import pytest

from pigmotion import surface
from pigmotion.session import Session, VideoEntry
from pigmotion.surface import (SurfaceResult, axis_mismatch_mm, build, coverage, grid, height_map, load_surface,
                               measured_radius_mm, profile_mm, save_surface, volume_from_height, write_tensors)

MM = 0.2                      # mm per px
ORIGIN = (700.3, 650.2)       # off-centre origin column
ANGLES9 = [20.0 * i for i in range(9)]
ORIENT = [("right", False), ("left", False), ("right", True), ("left", True)]


def axis(angle_deg, flip_y):
    """Lateral axis of a video in world x-y, written out here (not taken from the code under test)."""
    t = math.radians(angle_deg)
    return np.array([math.cos(t), -math.sin(t) if flip_y else math.sin(t)])


def put(s, i, k, F, r_range=(-60.0, 60.0), n_pts=25, pinned=False):
    """Sample z = F(x, y) [mm] along video i's plane and store it as that video's skin line at slice k."""
    a = axis(s.videos[i].angle_deg, s.flip_y)
    r = np.linspace(r_range[0], r_range[1], n_pts)
    z = F(r * a[0], r * a[1])
    sign = -1.0 if s.x_positive == "left" else 1.0
    s.set_profile(i, k, list(zip(ORIGIN[0] + sign * r / MM, ORIGIN[1] + z / MM)), pinned=pinned)


def make(angles, F=None, x_positive="right", flip_y=False, frames=5, ks=(0,), **kw):
    s = Session(videos=[VideoEntry(path=f"/x/{i:02d}.mp4", angle_deg=a, frame_count=frames, fps=30.0)
                        for i, a in enumerate(angles)], workflow="surface")
    for i in range(len(angles)):
        s.set_start(i, 0)
    s.x_positive, s.flip_y = x_positive, flip_y
    s.scale.p1, s.scale.p2, s.scale.mm = (0.0, 0.0), (0.0, 100.0), 100.0 * MM
    s.set_origin(ORIGIN)
    if F is not None:
        for k in ks:
            for i in range(len(angles)):
                put(s, i, k, F, **kw)
    return s


def at(s, k, x, y):
    """(height, measured) at one world point."""
    z, m = height_map(s, k, [x], [y])
    return float(z[0, 0]), bool(m[0, 0])


def plane(z0=-50.0, gx=0.15, gy=-0.08):
    return lambda x, y: z0 + gx * np.asarray(x) + gy * np.asarray(y)


# -- geometry conventions ------------------------------------------------------
def test_profile_mm_and_scale():
    s = make([0.0])
    s.set_profile(0, 0, [(ORIGIN[0] - 100, ORIGIN[1] - 250), (ORIGIN[0] + 50, ORIGIN[1] - 220)])
    r, z = profile_mm(s, 0, 0)
    assert r == pytest.approx([-20.0, 0.0, 10.0]) and z == pytest.approx([-50.0, -46.0, -44.0])   # r = 0 inserted
    s.x_positive = "left"
    r, z = profile_mm(s, 0, 0)
    assert r == pytest.approx([-10.0, 0.0, 20.0]) and z == pytest.approx([-44.0, -46.0, -50.0])   # still ascending
    s.set_profile(0, 1, [(ORIGIN[0] + 10, ORIGIN[1] - 250), (ORIGIN[0] + 50, ORIGIN[1] - 220)])
    r, z = profile_mm(s, 0, 1)
    assert r == pytest.approx([-10.0, -2.0])                                     # one-sided: no crossing added
    with pytest.raises(ValueError, match="no skin line"):
        profile_mm(s, 0, 2)


def test_orientation_by_hand():
    """Pixel lines written by hand: deeper on image-right. Where that lands in the world is the convention."""
    def session(angle, x_positive, flip_y):
        s = make([angle], x_positive=x_positive, flip_y=flip_y)
        s.set_profile(0, 0, [(ORIGIN[0] - 200, ORIGIN[1] - 300), (ORIGIN[0] + 200, ORIGIN[1] - 200)])   # z -60..-40
        return s
    for flip in (False, True):
        s = session(0.0, "right", flip)
        assert at(s, 0, 20.0, 0.0)[0] == pytest.approx(-45.0) and at(s, 0, -20.0, 0.0)[0] == pytest.approx(-55.0)
        s = session(0.0, "left", flip)                                           # image-left is +x
        assert at(s, 0, 20.0, 0.0)[0] == pytest.approx(-55.0) and at(s, 0, -20.0, 0.0)[0] == pytest.approx(-45.0)
    s = session(90.0, "right", False)                                            # image-right is +y
    assert at(s, 0, 0.0, 20.0)[0] == pytest.approx(-45.0) and at(s, 0, 0.0, -20.0)[0] == pytest.approx(-55.0)
    s = session(90.0, "right", True)                                             # flip_y: image-right is -y
    assert at(s, 0, 0.0, 20.0)[0] == pytest.approx(-55.0) and at(s, 0, 0.0, -20.0)[0] == pytest.approx(-45.0)
    s = session(90.0, "left", True)
    assert at(s, 0, 0.0, 20.0)[0] == pytest.approx(-45.0)
    assert at(s, 0, 0.0, 0.0)[0] == pytest.approx(-50.0)                         # z < 0: above the origin


@pytest.mark.parametrize("x_positive,flip_y", ORIENT)
def test_plane_exact_on_spokes_bounded_between(x_positive, flip_y):
    F = plane()
    s = make(ANGLES9, F, x_positive=x_positive, flip_y=flip_y)
    for i, ang in enumerate(ANGLES9):
        a = axis(ang, flip_y)
        for r in (-59.9, -31.7, -3.3, 0.0, 12.34, 47.1, 60.0):
            z, m = at(s, 0, r * a[0], r * a[1])
            assert abs(z - F(r * a[0], r * a[1])) <= 1e-6 and m
    x = np.linspace(-42, 42, 29)
    z, m = height_map(s, 0, x, x)
    X, Y = np.meshgrid(x, x, indexing="ij")
    rho = np.hypot(X, Y)
    bound = math.hypot(0.15, 0.08) * rho * (1 - math.cos(math.radians(10.0)))    # linear blend of a sinusoid
    assert m.all()
    assert np.all(np.abs(z - F(X, Y)) <= bound + 1e-9)
    assert np.abs(z - F(X, Y)).max() > 1e-3                                      # the bound is not vacuous


@pytest.mark.parametrize("x_positive,flip_y", ORIENT)
def test_paraboloid(x_positive, flip_y):
    c = 0.004
    F = lambda x, y: -50.0 + c * (np.asarray(x) ** 2 + np.asarray(y) ** 2)
    s = make(ANGLES9, F, x_positive=x_positive, flip_y=flip_y)                   # knots every 5 mm
    x = np.linspace(-42, 42, 33)
    z, m = height_map(s, 0, x, x)
    X, Y = np.meshgrid(x, x, indexing="ij")
    err = z - F(X, Y)
    assert np.all(err >= -1e-9) and err.max() <= c * 5.0 ** 2 / 4 + 1e-9         # chords lie above a convex bowl
    assert at(s, 0, 0.0, 0.0)[0] == pytest.approx(-50.0, abs=1e-9)


def test_saddle_between_spokes_is_bounded():
    F = lambda x, y: -50.0 + 0.002 * (np.asarray(x) ** 2 - np.asarray(y) ** 2)   # ~cos(2 phi): not symmetric
    s = make(ANGLES9, F, n_pts=121)
    x = np.linspace(-40, 40, 21)
    z, _ = height_map(s, 0, x, x)
    X, Y = np.meshgrid(x, x, indexing="ij")
    rho2 = X ** 2 + Y ** 2
    bound = 0.002 * rho2 * (1 - math.cos(math.radians(20.0))) + 0.002 * 1.0 ** 2 / 4
    assert np.all(np.abs(z - F(X, Y)) <= bound + 1e-9)


# -- edge hold, measured mask, few views -----------------------------------------
def test_edge_hold_and_measured_mask():
    F = plane()
    s = make([0.0, 90.0], F)
    assert at(s, 0, 80.0, 0.0) == (pytest.approx(F(60.0, 0.0)), False)           # held at the edge height
    assert at(s, 0, 0.0, -75.0) == (pytest.approx(F(0.0, -60.0)), False)
    z, m = at(s, 0, 80 * math.cos(math.pi / 4), 80 * math.sin(math.pi / 4))
    assert z == pytest.approx((F(60.0, 0.0) + F(0.0, 60.0)) / 2) and not m       # blend of the two held edges
    assert at(s, 0, 30.0, 30.0)[1] and at(s, 0, 60.0, 0.0)[1] and not at(s, 0, 60.5, 0.0)[1]
    put(s, 0, 0, F, r_range=(5.0, 60.0))                                         # does not reach the axis
    assert at(s, 0, 2.0, 0.0) == (pytest.approx(F(5.0, 0.0)), False)             # inner hold
    assert at(s, 0, 30.0, 0.0) == (pytest.approx(F(30.0, 0.0)), True)
    assert at(s, 0, -30.0, 0.0)[0] == pytest.approx((F(0.0, 30.0) + F(0.0, -30.0)) / 2)   # no spoke at 180 deg


def test_one_video_two_spokes():
    F = plane(gx=0.2, gy=0.0)
    s = make([0.0], F, r_range=(-40.0, 60.0), n_pts=21)
    assert at(s, 0, 25.0, 0.0) == (pytest.approx(F(25.0, 0.0)), True)
    assert at(s, 0, 0.0, 30.0)[0] == pytest.approx((F(30.0, 0.0) + F(-30.0, 0.0)) / 2)    # halfway in angle
    assert at(s, 0, 0.0, 50.0) == (pytest.approx((F(50.0, 0.0) + F(-40.0, 0.0)) / 2), True)   # blended range = 50
    assert not at(s, 0, 0.0, 50.5)[1]
    assert measured_radius_mm(s) == pytest.approx(40.0)


def test_single_spoke_is_a_surface_of_revolution():
    F = plane(gx=0.2, gy=0.0)
    s = make([0.0], F, r_range=(0.0, 60.0))
    for phi in (0.3, 2.0, 4.5):
        assert at(s, 0, 30 * math.cos(phi), 30 * math.sin(phi)) == (pytest.approx(F(30.0, 0.0)), True)
    assert at(s, 0, 0.0, -70.0) == (pytest.approx(F(60.0, 0.0)), False)


def test_shared_azimuth_is_averaged():
    F = plane()
    x = np.linspace(-50, 50, 11)
    ref = height_map(make([0.0, 60.0], F), 0, x, x)[0]
    s = make([0.0, 60.0, 180.0, 360.0], F)                                       # 180 and 360 repeat 0's plane
    assert np.allclose(height_map(s, 0, x, x)[0], ref, atol=1e-9)
    put(s, 2, 0, lambda x, y: F(x, y) + 3.0)                                     # one of three planes 3 mm deeper
    assert at(s, 0, 20.0, 0.0)[0] == pytest.approx(F(20.0, 0.0) + 1.0)
    put(s, 2, 0, lambda x, y: F(x, y) + 3.0, r_range=(-60.0, 10.0))              # covers only x >= -10 (it is flipped)
    assert at(s, 0, -30.0, 0.0)[0] == pytest.approx(F(-30.0, 0.0))               # outside its range: not averaged in
    assert at(s, 0, 30.0, 0.0)[0] == pytest.approx(F(30.0, 0.0) + 1.0)


def test_errors():
    s = make(ANGLES9)
    with pytest.raises(ValueError, match="no skin lines"):
        height_map(s, 0, [0.0], [0.0])
    put(s, 0, 0, plane())
    with pytest.raises(ValueError, match="no skin lines at frame 1"):
        height_map(s, 1, [0.0], [0.0])
    s.set_origin(None)
    with pytest.raises(ValueError, match="origin"):
        height_map(s, 0, [0.0], [0.0])
    s.set_origin(ORIGIN)
    s.scale.mm = None
    with pytest.raises(ValueError, match="scale"):
        height_map(s, 0, [0.0], [0.0])


def test_axis_mismatch_and_measured_radius():
    F = plane()
    s = make([0.0, 60.0, 120.0], F, ks=(0, 1))
    assert axis_mismatch_mm(s, 0) == pytest.approx(0.0, abs=1e-9)
    put(s, 1, 0, lambda x, y: F(x, y) + 1.5)
    assert axis_mismatch_mm(s, 0) == pytest.approx(1.5)
    put(s, 2, 0, lambda x, y: F(x, y) - 4.0, r_range=(3.0, 55.0))                # does not cover the axis: ignored
    assert axis_mismatch_mm(s, 0) == pytest.approx(1.5)
    assert math.isnan(axis_mismatch_mm(make([0.0], F), 0)) and math.isnan(axis_mismatch_mm(s, 3))
    assert measured_radius_mm(s, 0) == pytest.approx(55.0)
    put(s, 0, 1, F, r_range=(-30.0, 60.0))
    assert measured_radius_mm(s, 1) == pytest.approx(30.0) and measured_radius_mm(s) == pytest.approx(30.0)
    assert math.isnan(measured_radius_mm(make([0.0]))) and math.isnan(measured_radius_mm(s, 4))


# -- grid and tensor ---------------------------------------------------------------
def test_grid():
    s = make([0.0, 90.0], plane(), r_range=(-33.3, 41.0))
    s.volume.voxel_mm, s.volume.half_width_mm, s.volume.below_mm = 0.5, 10.2, 3.0
    x, y, z = grid(s)
    assert len(x) == len(y) == 43 and x[0] == -10.5 and x[-1] == 10.5 and x[21] == 0.0 and np.array_equal(x, y)
    assert len(z) == 284 + 6 + 1 and z[0] == -142.0 and z[284] == 0.0 and z[-1] == 3.0
    assert np.allclose(np.diff(x), 0.5) and np.allclose(np.diff(z), 0.5)
    s.volume.half_width_mm = 10.0                                                # exact multiple: no extra voxel
    assert len(grid(s)[0]) == 41
    s.volume.half_width_mm = None                                                # measured skin radius
    assert grid(s)[0][-1] == 33.5
    s.volume.voxel_mm = 0.0
    with pytest.raises(ValueError):
        grid(s)
    with pytest.raises(ValueError, match="half-width"):
        grid(make([0.0]))


def test_volume_from_height_index_convention():
    z_map = np.array([[-3.5, -2.5, 0.5], [-1.5, 1.5, -10.0]])                    # (nx, ny) = (2, 3)
    z_mm = np.arange(-4, 3).astype(float)
    v = volume_from_height(z_map, z_mm, 1480.0, 1540.0)
    assert v.shape == (2, 3, 7) and v.dtype == np.float32
    for ix in range(2):
        for iy in range(3):
            for iz in range(7):
                assert v[ix, iy, iz] == (1480.0 if z_mm[iz] < z_map[ix, iy] else 1540.0)
    assert (v[1, 2] == 1540.0).all() and v[0, 2].tolist() == [1480.0] * 5 + [1540.0] * 2
    on = volume_from_height(np.array([[0.0]]), np.array([-1.0, 0.0, 1.0]), 1.0, 2.0)
    assert on[0, 0].tolist() == [1.0, 2.0, 2.0]                                  # a voxel on the skin is tissue


@pytest.mark.parametrize("x_positive,flip_y", ORIENT)
def test_tensor_axes_follow_the_world(x_positive, flip_y):
    F = lambda x, y: -20.25 + 0.5 * np.asarray(x) - 0.25 * np.asarray(y)         # never on a voxel centre
    s = make([0.0, 90.0], F, x_positive=x_positive, flip_y=flip_y, r_range=(-30.0, 30.0), n_pts=3)
    s.volume.half_width_mm, s.volume.depth_mm, s.volume.below_mm = 12.0, 40.0, 5.0
    res = build(s)
    v = res.volume(0)
    assert v.shape == res.shape == (25, 25, 46)
    cx = cy = 12
    for ix in (0, 5, 12, 24):                                                    # along world x (on the 0 deg spoke)
        col = v[ix, cy]
        assert np.array_equal(col == 1480.0, res.z_mm < F(res.x_mm[ix], 0.0))
    for iy in (0, 7, 12, 24):                                                    # along world y (90 deg spoke)
        assert np.array_equal(v[cx, iy] == 1480.0, res.z_mm < F(0.0, res.y_mm[iy]))
    assert (v[24, cy] == 1480.0).sum() > (v[0, cy] == 1480.0).sum()              # skin deeper toward +x
    assert (v[cx, 0] == 1480.0).sum() > (v[cx, 24] == 1480.0).sum()              # and toward -y
    assert set(np.unique(v)) == {np.float32(1480.0), np.float32(1540.0)}


# -- ray check -------------------------------------------------------------------
def cov_session(F, r_range, aperture=120.0, depth=100.0):
    s = make(ANGLES9, F, r_range=r_range)
    s.volume.depth_mm, s.volume.aperture_mm = depth, aperture                    # sin a = 0.6, tan a = 0.75
    return s


def test_coverage_flat_skin():
    flat = lambda x, y: -40.0 + 0.0 * np.asarray(x)
    c = coverage(cov_session(flat, (-35.0, 35.0)), 0)
    assert c.alpha_deg == pytest.approx(math.degrees(math.asin(0.6)))
    assert np.allclose(c.crossing_rho_mm, 30.0, atol=1e-9) and np.allclose(c.measured_rho_mm, 35.0)
    assert c.ok and c.margin_mm == pytest.approx(5.0) and c.hole_mm == 0.0 and not c.rim_in_tissue
    assert len(c.phi_deg) == 180 and c.phi_deg[1] - c.phi_deg[0] == pytest.approx(2.0)
    c = coverage(cov_session(flat, (-25.0, 25.0)), 0)                            # the cone leaves the footprint
    assert not c.ok and c.margin_mm == pytest.approx(-5.0)
    assert np.allclose(c.crossing_rho_mm, 30.0, atol=1e-9)                       # found on the edge-held surface
    assert len(coverage(cov_session(flat, (-35.0, 35.0)), 0, dphi_deg=0.5).phi_deg) == 720


def test_coverage_tilted_skin():
    s = cov_session(lambda x, y: -40.0 + 0.2 * np.asarray(x), (-35.0, 35.0))
    c = coverage(s, 0)
    j0, j180 = 0, 90
    assert c.crossing_rho_mm[j0] == pytest.approx(40.0 / (1 / 0.75 + 0.2), abs=1e-9)      # 26.09 mm
    # at 180 deg the plane would be met at 40 / (1 / 0.75 - 0.2) = 35.29 mm, past the 35 mm of measured skin:
    # there the surface is held at its edge height -47, so the ray enters at 47 * 0.75
    assert c.crossing_rho_mm[j180] == pytest.approx(35.25, abs=1e-9)
    assert not c.ok and c.phi_worst_deg == pytest.approx(180.0) and c.margin_mm == pytest.approx(-0.25)
    s.volume.aperture_mm = 100.0                                                 # tan a = 0.5774: crossing 26.1 mm
    c = coverage(s, 0)
    assert c.ok and c.margin_mm == pytest.approx(35.0 - 40.0 / (math.sqrt(3) - 0.2))


def test_coverage_hole_rim_and_none():
    flat = lambda x, y: -40.0 + 0.0 * np.asarray(x)
    s = cov_session(flat, (-35.0, 35.0))
    put(s, 3, 0, flat, r_range=(2.0, 35.0))                                      # one line misses the axis
    c = coverage(s, 0)
    assert not c.ok and c.hole_mm == pytest.approx(2.0) and c.margin_mm == pytest.approx(5.0)
    deep = cov_session(lambda x, y: -90.0 + 0.0 * np.asarray(x), (-70.0, 70.0))  # rim at z = -80: inside tissue
    c = coverage(deep, 0)
    assert c.rim_in_tissue and not c.ok and np.allclose(c.crossing_rho_mm, 60.0)
    above = cov_session(lambda x, y: 5.0 + 0.0 * np.asarray(x), (-35.0, 35.0))   # origin in the water
    c = coverage(above, 0)
    assert np.allclose(c.crossing_rho_mm, 0.0) and c.ok
    s.volume.aperture_mm = None
    assert coverage(s, 0) is None


# -- build -----------------------------------------------------------------------
def moving(k):
    return lambda x, y: -40.25 - k + 0.1 * np.asarray(x) + 0.05 * np.asarray(y)


def build_session():
    s = make([0.0, 60.0, 120.0], frames=6)                                       # L = 6
    for k in range(5):
        for i in range(3):
            put(s, i, k, moving(k), r_range=(-30.0 - i, 32.0), pinned=(i == 0 and k == 2))
    s.remove_profile(1, 3)
    s.remove_profile(1, 4)
    s.remove_profile(2, 4)
    return s


def test_build_default_steps_and_fields():
    s = build_session()
    calls = []
    res = build(s, progress=lambda d, t: calls.append((d, t)))
    assert isinstance(res, SurfaceResult) and calls == [(i + 1, 5) for i in range(5)]
    assert res.frames.tolist() == [0, 1, 2, 3, 4] and res.length == 5            # k = 5: no line in any video
    assert res.t_s == pytest.approx(np.arange(5) / 30.0) and res.fps == 30.0
    assert res.n_views.tolist() == [3, 3, 3, 2, 1]
    assert res.half_width_mm == pytest.approx(30.0) and res.measured_radius_mm.tolist() == pytest.approx([30.0] * 5)
    assert res.x_mm.tolist() == list(range(-30, 31)) and np.array_equal(res.x_mm, res.y_mm)
    assert res.z_mm[0] == -142.0 and res.z_mm[-1] == 0.0 and res.shape == (61, 61, 143)
    assert res.height_mm.shape == (5, 61, 61) and res.height_mm.dtype == np.float32 and res.measured.dtype == bool
    for t in range(5):
        assert res.height_mm[t, 30, 30] == pytest.approx(-40.25 - t)             # at the origin column
        assert res.height_mm[t, 50, 30] == pytest.approx(-40.25 - t + 2.0)       # x = +20 on the 0 deg spoke
        assert np.array_equal(res.height_mm[t], height_map(s, t, res.x_mm, res.y_mm)[0].astype(np.float32))
        assert np.array_equal(res.volume(t), volume_from_height(res.height_mm[t], res.z_mm, 1480.0, 1540.0))
    assert not res.measured[0, 0, 0] and res.measured[0, 30, 30]                 # box corner: rho = 42 > 30
    assert res.coverage_ok.all() and np.isnan(res.coverage_margin_mm).all()      # no aperture entered
    assert res.axis_mismatch_mm[:4] == pytest.approx(0.0, abs=1e-9) and math.isnan(res.axis_mismatch_mm[4])
    assert res.names == ["00.mp4", "01.mp4", "02.mp4"] and res.angles_deg.tolist() == [0.0, 60.0, 120.0]
    assert res.mm_per_px == pytest.approx(MM) and res.origin_px == ORIGIN
    assert (res.c_above_m_s, res.c_below_m_s, res.voxel_mm, res.depth_mm) == (1480.0, 1540.0, 1.0, 142.0)
    assert res.index_of(3) == 3
    sm = res.summary()
    json.dumps(sm)
    assert sm["time_steps"] == 5 and sm["tensor_shape"] == [61, 61, 143] and sm["edge_held"] is True
    assert sm["coverage_checked"] is False and sm["coverage_bad_frames"] == [] and sm["n_views_min"] == 1
    assert sm["axis_mismatch_mm_max"] == pytest.approx(0.0, abs=1e-9)


def test_build_settings_subset_and_coverage():
    s = build_session()
    s.volume.c_above_m_s, s.volume.c_below_m_s = 1500.0, 1600.0
    s.volume.voxel_mm, s.volume.half_width_mm, s.volume.depth_mm, s.volume.below_mm = 2.0, 45.0, 100.0, 8.0
    s.volume.aperture_mm = 120.0
    s.x_positive = "left"
    res = build(s, ks=[3, 1])
    assert res.frames.tolist() == [3, 1] and res.t_s == pytest.approx([0.1, 1 / 30])
    assert res.shape == (47, 47, 55) and res.x_mm[-1] == 46.0 and res.z_mm[0] == -100.0 and res.z_mm[-1] == 8.0
    assert res.half_width_mm == 45.0 and res.x_sign == -1 and res.aperture_mm == 120.0
    assert set(np.unique(res.volume(0))) == {np.float32(1500.0), np.float32(1600.0)}
    assert res.index_of(1) == 1
    with pytest.raises(KeyError):
        res.index_of(2)
    for t, k in enumerate([3, 1]):
        c = coverage(s, k)
        assert res.coverage_ok[t] == c.ok and res.coverage_margin_mm[t] == pytest.approx(c.margin_mm)
    assert not res.coverage_ok.any() and (res.coverage_margin_mm < 0).all()      # 30 mm of skin, crossing ~31 mm
    assert res.summary()["coverage_bad_frames"] == [3, 1] and res.summary()["coverage_worst_frame"] in (1, 3)
    s.volume.aperture_mm = 60.0
    assert build(s).coverage_ok.all()


def test_build_errors_and_cancel():
    s = build_session()
    with pytest.raises(ValueError, match=r"frame\(s\) \[5\]"):
        build(s, ks=[0, 5])
    with pytest.raises(ValueError, match="no time steps"):
        build(s, ks=[])
    assert build(s, cancel=lambda: True) is None
    n = []
    assert build(s, cancel=lambda: len(n) >= 2 or n.append(1)) is None
    t = build_session()
    t.set_origin(None)
    with pytest.raises(ValueError, match="origin not set"):
        build(t)
    t = build_session()
    t.scale.mm = None
    with pytest.raises(ValueError, match="scale not set"):
        build(t)
    t = build_session()
    t.videos[0].start = None
    with pytest.raises(ValueError, match="common length"):
        build(t)
    t = build_session()
    t.clear_profiles()
    with pytest.raises(ValueError, match="no skin lines"):
        build(t)
    t = build_session()
    t.volume.aperture_mm = 1000.0
    with pytest.raises(ValueError, match="aperture_mm"):
        build(t)


# -- files -----------------------------------------------------------------------
def same(a: SurfaceResult, b: SurfaceResult):
    for name in ("frames", "t_s", "height_mm", "measured", "x_mm", "y_mm", "z_mm", "n_views", "axis_mismatch_mm",
                 "coverage_ok", "coverage_margin_mm", "measured_radius_mm", "angles_deg"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, name
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), name
    for name in ("c_above_m_s", "c_below_m_s", "voxel_mm", "names", "mm_per_px", "origin_px", "fps", "x_sign",
                 "flip_y", "depth_mm", "below_mm", "half_width_mm", "aperture_mm"):
        assert getattr(a, name) == getattr(b, name), name
        assert type(getattr(a, name)) is type(getattr(b, name)), name


@pytest.mark.parametrize("aperture", [None, 60.0])
def test_save_load_round_trip(tmp_path, aperture):
    s = build_session()
    s.flip_y = True
    s.volume.aperture_mm = aperture
    res = build(s)
    npz, js = save_surface(res, s, tmp_path / "skin_surface")                    # suffix added
    assert npz == tmp_path / "skin_surface.npz" and js == tmp_path / "skin_surface.json"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["skin_surface.json", "skin_surface.npz"]   # no temp files
    back = load_surface(npz)
    same(res, back)
    for k in (0, 4):
        assert np.array_equal(surface.volume(npz, k), res.volume(res.index_of(k)))
        assert np.array_equal(surface.volume(str(npz), k), surface.volume(res, k))
    with pytest.raises(KeyError):
        surface.volume(npz, 5)
    with np.load(npz, allow_pickle=False) as f:                                  # plain arrays only
        assert f["height_mm"].shape == (5, 61, 61) and int(f["format_version"]) == surface.FORMAT_VERSION

    d = json.loads(js.read_text())
    assert d["npz"] == "skin_surface.npz" and d["format_version"] == 1
    conv = d["conventions"]
    assert "no sound-speed depth correction" in conv["depth_scale"]
    assert "edge height" in conv["edge_hold"] and "[ix, iy, iz]" in conv["tensor"] and "+z deeper" in conv["z"]
    assert conv["flip_y"] is True and conv["x_sign"] == 1 and conv["x_positive"] == "right"
    assert [v["name"] for v in d["videos"]] == ["00.mp4", "01.mp4", "02.mp4"]
    assert d["videos"][0]["pinned"] == [2] and d["videos"][1]["skin_line_frames"] == 3
    assert d["videos"][1]["angle_deg"] == 60.0 and d["videos"][1]["azimuth_deg"] == pytest.approx(-60.0)
    assert d["settings"]["volume"]["aperture_mm"] == aperture and d["settings"]["mm_per_px"] == pytest.approx(MM)
    assert d["settings"]["origin_px"] == list(ORIGIN) and d["settings"]["skin_detector"]["band_px"] == 40.0
    assert d["qa"] == json.loads(json.dumps(res.summary()))
    again = Session.from_dict(d["session"])                                      # the session rebuilds the result
    same(build(again), res)
    assert save_surface(res, s, tmp_path / "skin_surface.npz")[0] == npz         # overwrite in place


def test_write_tensors(tmp_path):
    res = build(build_session())
    paths = write_tensors(res, tmp_path / "out")
    assert [p.name for p in paths] == [f"sound_speed_{k:04d}.npy" for k in range(5)]
    for k, p in enumerate(paths):
        a = np.load(p)
        assert a.dtype == np.float32 and a.shape == res.shape and np.array_equal(a, res.volume(k))
    some = write_tensors(res, tmp_path / "some", ks=[4, 1], stem="c")
    assert [p.name for p in some] == ["c_0004.npy", "c_0001.npy"]
    assert sorted(p.name for p in (tmp_path / "some").iterdir()) == ["c_0001.npy", "c_0004.npy"]
    assert np.array_equal(np.load(some[0]), surface.volume(res, 4))
    with pytest.raises(KeyError):
        write_tensors(res, tmp_path / "bad", ks=[0, 9])
    assert not (tmp_path / "bad").exists() or not list((tmp_path / "bad").iterdir())   # nothing half-written


# -- QA beyond the measured-footprint check --------------------------------------
def test_cone_outside_box_and_reach():
    """Flat skin at z = -40, R = 100, D = 120 (tan a = 0.75): the cone meets the skin at rho = 30 mm."""
    s = cov_session(lambda x, y: -40.0 + 0 * np.asarray(x), (-60.0, 60.0))
    s.volume.half_width_mm = 10.0                      # the check on the measured skin passes, the box is too narrow
    res = build(s)
    assert res.coverage_ok.all() and res.coverage_reach_mm == pytest.approx([30.0], abs=0.05)
    assert res.box_half_mm == pytest.approx(10.5) and res.cone_outside_box.all()
    assert res.summary()["cone_outside_box_frames"] == [0] and res.summary()["box_half_mm"] == pytest.approx(10.5)
    s.volume.half_width_mm = 30.0
    assert not build(s).cone_outside_box.any()
    s.volume.aperture_mm = None
    res = build(s)
    assert np.isnan(res.coverage_reach_mm).all() and not res.cone_outside_box.any()
    assert res.summary()["cone_outside_box_frames"] == []


def test_reach_is_the_square_box_extent():
    """Tilted skin: the crossing is farthest along -x, where the skin is farthest above the origin; reach is
    the largest |x| or |y| over the ring, not its largest radius along a diagonal."""
    s = make([0.0, 45.0, 90.0, 135.0], plane(-40.0, 0.2, 0.0), r_range=(-70.0, 70.0))
    s.volume.depth_mm, s.volume.aperture_mm = 100.0, 120.0
    c = coverage(s, 0)
    x = c.crossing_rho_mm * np.cos(np.radians(c.phi_deg))
    y = c.crossing_rho_mm * np.sin(np.radians(c.phi_deg))
    assert c.reach_mm == pytest.approx(max(np.abs(x).max(), np.abs(y).max()))
    assert c.reach_mm < c.crossing_rho_mm.max() + 1e-9
    assert c.reach_mm == pytest.approx(40.0 / (4 / 3 - 0.2), abs=0.1)   # along -x: rho (1/tan a - g) = |z0|


@pytest.mark.parametrize("angles, gap", [([0.0], 180.0), ([0.0, 10.0], 170.0), (ANGLES9, 20.0),
                                         ([0.0, 45.0, 90.0, 135.0], 45.0)])
def test_max_gap_deg(angles, gap):
    res = build(make(angles, plane()))
    assert res.max_gap_deg == pytest.approx([gap]) and res.summary()["max_gap_deg_max"] == pytest.approx(gap)


def test_hole_and_rim_flags_in_result(tmp_path):
    s = cov_session(plane(-40.0, 0.0, 0.0), (-60.0, 60.0))
    put(s, 0, 0, plane(-40.0, 0.0, 0.0), r_range=(5.0, 60.0))          # video 0 no longer reaches the axis
    res = build(s)
    assert not res.coverage_ok[0] and res.coverage_hole_mm[0] == pytest.approx(5.0)
    assert res.summary()["coverage_hole_frames"] == [0] and not res.coverage_rim_in_tissue.any()
    npz, js = save_surface(res, s, tmp_path / "q")
    back = load_surface(npz)
    assert back.coverage_hole_mm == pytest.approx(res.coverage_hole_mm) and back.max_gap_deg == pytest.approx(res.max_gap_deg)
    d = json.loads(js.read_text())
    assert d["grid"]["origin_index"] == [int(np.argmin(np.abs(a))) for a in (res.x_mm, res.y_mm, res.z_mm)]
    assert d["grid"]["z_mm"] == [res.z_mm[0], res.z_mm[-1]] and "LEFT-handed" in d["conventions"]["frame"]
