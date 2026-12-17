"""Skin-line detector on synthetic frames: speckled tissue under a black standoff inside a sector, with
text-like blobs, a thin probe-face arc, a grey bar and depth ticks as overlays."""
from pathlib import Path

import numpy as np
import pytest

from pigmotion.session import Session, SkinSettings
from pigmotion.skin import detect_skin, profile_y, retrack_plan, simplify, track_skin

H, W = 720, 960
XL, XR, Y_APEX, EDGE = 300.0, 660.0, 200.0, 1.6     # sector side edges: slope EDGE, through (XL / XR, Y_APEX)


def skin_y(x, shift=0.0, tilt=0.12):
    """True interface: tilted, gently curved."""
    x = np.asarray(x, float)
    return 250.0 + shift + tilt * (x - 480.0) + 14.0 * np.sin((x - 200.0) / 110.0)


def sector_bounds(shift=0.0, tilt=0.12):
    """x where the interface meets the left / right sector edge (dense search)."""
    x = np.arange(0, W, 0.25)
    inside = (skin_y(x, shift, tilt) >= Y_APEX + EDGE * (XL - x)) & (skin_y(x, shift, tilt) >= Y_APEX + EDGE * (x - XR))
    xs = x[inside]
    return float(xs[0]), float(xs[-1])


def make_frame(shift=0.0, tilt=0.12, seed=0, overlays=True, rgb=True, layer=None):
    """uint8 frame. layer = (thickness_px, grey): a dimmer layer on top of the tissue."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    xc, yc = xx + 0.5, yy + 0.5
    sector = (yc >= Y_APEX + EDGE * (XL - xc)) & (yc >= Y_APEX + EDGE * (xc - XR)) & (yc < 640)
    top = skin_y(xc, shift, tilt)
    level = np.full((H, W), 150.0)
    level *= 0.75 + 0.25 * np.cos(yc / 37.0 + xc / 90.0)           # hypoechoic patches
    if layer is not None:
        level = np.where(yc < top + layer[0], layer[1], level)
    speckle = rng.rayleigh(0.8, (H, W))
    k = np.array([0.25, 0.5, 0.25])
    for ax in (0, 1):                                              # ~2 px speckle grain
        speckle = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), ax, speckle)
    img = np.where(sector & (yc >= top), level * speckle, 0.0)
    if overlays:
        for _ in range(60):                                        # text-like blobs, top and bottom
            x0, y0 = rng.integers(5, 420), rng.integers(8, 28)
            img[y0:y0 + rng.integers(3, 16), x0:x0 + rng.integers(2, 5)] = 230
            x0, y0 = rng.integers(330, 900), rng.integers(672, 695)
            img[y0:y0 + rng.integers(3, 16), x0:x0 + rng.integers(2, 5)] = 230
        arc = 60.0 + 30.0 * (1 - ((xc - 480.0) / 130.0) ** 2)      # thin probe-face arc above the skin
        img[(np.abs(yc - arc) < 1.5) & (np.abs(xc - 480.0) < 130)] = 120
        img[260:440, 10:38] = np.linspace(255, 0, 180)[:, None]    # grey-scale bar
        img[100:640:36, 930:945] = 200                             # depth ticks
        img[100:102, 925:950] = 200
    g = np.clip(img, 0, 255).astype(np.uint8)
    out = np.stack([g, g, g], axis=-1) if rgb else g
    out.flags.writeable = False
    return out


def check_line(pts, shift=0.0, tilt=0.12, tol=1.0, extent=10.0):
    assert pts is not None and 2 <= len(pts) <= 40
    x = np.array([p[0] for p in pts])
    assert np.all(np.diff(x) > 0)
    xa, xb = sector_bounds(shift, tilt)
    assert abs(x[0] - xa) <= extent and abs(x[-1] - xb) <= extent, (x[0], xa, x[-1], xb)
    xs = np.arange(xa + 15, xb - 15, 1.0)
    err = np.abs(profile_y(pts, xs) - skin_y(xs, shift, tilt))
    assert np.nanmedian(err) <= tol, np.nanmedian(err)
    assert np.nanmax(err) <= 4 * tol, np.nanmax(err)
    return err


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detects_curved_interface(seed):
    frame = make_frame(seed=seed)
    before = frame.copy()
    pts = detect_skin(frame)
    check_line(pts)
    assert np.array_equal(frame, before) and not frame.flags.writeable     # never written into


def test_grey_input_and_tilt_sign():
    for tilt in (-0.25, 0.3):
        pts = detect_skin(make_frame(tilt=tilt, rgb=False, seed=3))
        check_line(pts, tilt=tilt)


def test_overlays_do_not_move_the_line():
    a = detect_skin(make_frame(seed=4, overlays=True))
    b = detect_skin(make_frame(seed=4, overlays=False))
    xs = np.arange(a[0][0] + 10, a[-1][0] - 10, 5.0)
    assert np.nanmax(np.abs(profile_y(a, xs) - profile_y(b, xs))) <= 1.5


def test_control_points_stay_near_dense_line():
    """A tighter tolerance gives more points on the same line."""
    frame = make_frame(seed=5)
    coarse = detect_skin(frame, settings=SkinSettings(tol_px=1.0))
    fine = detect_skin(frame, settings=SkinSettings(tol_px=0.05))
    assert len(fine) > len(coarse)
    xs = np.array([p[0] for p in fine])
    assert np.max(np.abs(profile_y(coarse, xs) - np.array([p[1] for p in fine]))) <= 1.0 + 0.05 + 0.02


def test_no_skin():
    assert detect_skin(np.zeros((H, W, 3), np.uint8)) is None
    assert detect_skin(np.zeros((40, 30), np.uint8)) is None                 # too small for the windows
    only_overlays = make_frame(seed=6).copy()
    only_overlays[150:660, 60:920] = 0
    assert detect_skin(only_overlays) is None
    assert detect_skin(make_frame(seed=6), settings=SkinSettings(min_contrast=400.0)) is None


def test_prior_restricts_to_band():
    frame = make_frame(seed=7)
    free = detect_skin(frame)
    seeded = detect_skin(frame, prior=free)
    xs = np.arange(free[0][0] + 10, free[-1][0] - 10, 5.0)
    assert np.nanmax(np.abs(profile_y(seeded, xs) - profile_y(free, xs))) <= 1.5
    far = [(x, y + 120.0) for x, y in free]                                  # band_px = 40: skin out of reach
    got = detect_skin(frame, prior=far)
    assert got is None or np.nanmin(np.abs(profile_y(got, xs) - profile_y(free, xs))) > 40
    narrow = [p for p in free if 400 <= p[0] <= 560]                         # extent follows the prior
    got = detect_skin(frame, prior=narrow)
    assert got[0][0] >= narrow[0][0] - 40 - 6 and got[-1][0] <= narrow[-1][0] + 40 + 6
    assert detect_skin(frame, prior=[(300.0, 250.0)]) is None                # not a line


def test_prior_keeps_the_given_interface():
    """A dim layer over bright tissue: unseeded takes the first interface, a prior on the second keeps it."""
    frame = make_frame(seed=8, layer=(28.0, 45.0))
    xs = np.arange(360, 600, 5.0)
    first = detect_skin(frame)
    assert np.nanmedian(np.abs(profile_y(first, xs) - skin_y(xs))) <= 2.5
    lower = [(float(x), float(skin_y(x) + 28.0)) for x in np.arange(320, 640, 20)]
    got = detect_skin(frame, prior=lower)
    assert np.nanmedian(np.abs(profile_y(got, xs) - (skin_y(xs) + 28.0))) <= 2.5
    again = detect_skin(make_frame(seed=9, layer=(28.0, 45.0), shift=3.0), prior=got)     # and stays on it
    assert np.nanmedian(np.abs(profile_y(again, xs) - (skin_y(xs, 3.0) + 28.0))) <= 2.5


def test_track_moving_interface():
    shifts = [18.0 * np.sin(2 * np.pi * k / 24) for k in range(24)]           # up to ~4.7 px per frame
    frames = {k: make_frame(shift=s, seed=20 + k) for k, s in enumerate(shifts)}
    calls = []
    out = track_skin(frames.__getitem__, range(24), progress=lambda d, t: calls.append((d, t)))
    assert sorted(out) == list(range(24)) and calls == [(i + 1, 24) for i in range(24)]
    for k, s in enumerate(shifts):
        check_line(out[k], shift=s)
    back = track_skin(frames.__getitem__, range(10, -1, -1), seed=out[11])   # backward from a seed
    assert list(back) == list(range(10, -1, -1))
    check_line(back[0], shift=shifts[0])


def test_track_carries_forward_and_backfills():
    good = make_frame(seed=30)
    blank = np.zeros((H, W, 3), np.uint8)
    frames = {0: blank, 1: good, 2: blank, 3: blank, 4: good}
    out = track_skin(frames.__getitem__, range(5))
    assert sorted(out) == [0, 1, 2, 3, 4]
    assert out[0] == out[1] and out[2] == out[1] and out[3] == out[1]        # no holes
    check_line(out[4])
    assert track_skin(lambda k: blank, range(3)) == {}
    seed = out[1]
    assert track_skin(lambda k: blank, [5, 6], seed=seed) == {5: seed, 6: seed}
    n = []
    part = track_skin(frames.__getitem__, range(5), cancel=lambda: len(n) >= 2 or n.append(1))
    assert sorted(part) == [0, 1]


def test_retrack_plan():
    assert retrack_plan([], 4) == [(None, [0, 1, 2, 3])]
    assert retrack_plan([], 0) == []
    assert retrack_plan([0], 4) == [(0, [1, 2, 3])]
    assert retrack_plan([3], 4) == [(None, [0, 1, 2])]                       # lead-in: unseeded from frame 0
    assert retrack_plan({2, 5}, 8) == [(None, [0, 1]), (2, [3, 4]), (5, [6, 7])]
    assert retrack_plan([2, 3], 5) == [(None, [0, 1]), (3, [4])]                # adjacent pins: nothing between
    assert retrack_plan([2, 5, 99, -1], 8) == retrack_plan([2, 5], 8)        # out-of-range pins ignored
    # changed = a pinned frame: only what it seeds
    assert retrack_plan([2, 5], 8, changed=5) == [(5, [6, 7])]
    assert retrack_plan([2, 5], 8, changed=2) == [(2, [3, 4])]              # an edit never changes earlier frames
    # changed = a frame that lost its pin: that frame up to the next pin, seeded by the frame before it
    assert retrack_plan([2, 5], 8, changed=3) == [(2, [3, 4])]
    assert retrack_plan([5], 8, changed=2) == [(1, [2, 3, 4])]                # reset to auto: from frame 1's line
    assert retrack_plan([], 8, changed=2) == [(1, [2, 3, 4, 5, 6, 7])]
    assert retrack_plan([5], 8, changed=0) == [(None, [0, 1, 2, 3, 4])]
    for pins, n in (([2, 5], 8), ([0, 7], 8), ([4], 9), ([], 3)):            # every unpinned frame exactly once
        frames = [k for _, fs in retrack_plan(pins, n) for k in fs]
        assert sorted(frames) == [k for k in range(n) if k not in pins]


def test_profile_y_and_simplify():
    pts = [(10.0, 0.0), (20.0, 10.0), (40.0, 10.0)]
    y = profile_y(pts, [5, 10, 15, 30, 40, 41])
    assert np.isnan(y[0]) and np.isnan(y[-1])
    assert y[1:5].tolist() == [0.0, 5.0, 10.0, 10.0]
    assert np.isnan(profile_y([], [1.0])).all()

    x = np.linspace(0, 300, 301)
    dense = list(zip(x, 20 * np.sin(x / 40.0)))
    for tol in (0.2, 1.0, 3.0):
        s = simplify(dense, tol)
        assert s[0] == dense[0] and s[-1] == dense[-1] and set(s) <= set(dense)
        assert np.max(np.abs(profile_y(s, x) - np.array([p[1] for p in dense]))) <= tol + 1e-9
    assert len(simplify(dense, 3.0)) < len(simplify(dense, 0.2)) < len(dense)
    assert simplify([(0.0, 0.0), (1.0, 5.0)], 1.0) == [(0.0, 0.0), (1.0, 5.0)]
    assert simplify([(float(i), 2.0 * i) for i in range(50)], 0.01) == [(0.0, 0.0), (49.0, 98.0)]


def test_settings_live_in_the_session():
    s = Session()
    assert isinstance(s.skin, SkinSettings) and s.skin.band_px == 40.0
    s.skin.col_step_px = 8
    pts = detect_skin(make_frame(seed=11), settings=s.skin)
    check_line(pts, extent=12.0)
    assert all(abs((p[0] / 8) % 1 - 0.5) < 1e-9 for p in pts)                # column centres of the 8 px grid


VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))


@pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")
def test_example_videos_first_frames():
    """Sanity on real frames: one line across the sector top, under the overlays, steady frame to frame."""
    import cv2
    for path in (VIDEOS[0], VIDEOS[len(VIDEOS) // 2], VIDEOS[-1]):
        cap = cv2.VideoCapture(str(path))
        frames = []
        for _ in range(6):
            ok, bgr = cap.read()
            assert ok
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        out = track_skin(frames.__getitem__, range(6))
        assert sorted(out) == list(range(6))
        xs = np.arange(450, 950, 10.0)
        for k in range(6):
            pts = np.array(out[k])
            assert len(pts) <= 40 and 300 <= pts[0, 0] <= 430 and 950 <= pts[-1, 0] <= 1120, (path.name, pts[[0, -1]])
            assert pts[:, 1].min() > 230 and pts[:, 1].max() < 480, path.name      # below the arc, above deep tissue
            assert np.max(np.abs(np.diff(pts[:, 1]) / np.diff(pts[:, 0]))) <= 1.0
        Y = np.array([profile_y(out[k], xs) for k in range(6)])
        assert not np.isnan(Y).any() and np.abs(np.diff(Y, axis=0)).max() <= 12.0, path.name
