"""Independent checks for the pigmotion core: hand-computed expectations, no
re-use of the projection code under test. Drop into tests/ alongside the suite.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pigmotion.export import export
from pigmotion.fusion import fuse, fuse_session, interpolate_track
from pigmotion.session import Session, VideoEntry

C45 = math.sqrt(0.5)
# plain per-frame least squares (fusion.py: lam = 0, no out-of-plane term) with an open end: these
# fixtures end on the displaced frame, which the closed loop would pin to the origin
LS = dict(smoothing=0.0, mu=0.0, closed=False)
OPEN = dict(closed=False)


def _two_frame(*per_video):
    """per_video: (dpx, dpy) image displacement at k=1 per video; k=0 at (100, 200)."""
    tr = np.empty((len(per_video), 2, 2))
    tr[:, 0] = (100.0, 200.0)
    for i, (dx, dy) in enumerate(per_video):
        tr[i, 1] = (100.0 + dx, 200.0 + dy)
    return tr


def _session(angles, L=5, fps=30.0, **kw):
    s = Session(videos=[VideoEntry(f"/v/{i}.mp4", angle_deg=a, frame_count=20 + i, fps=fps)
                        for i, a in enumerate(angles)], **kw)
    for i in range(len(angles)):
        s.set_start(i, 20 + i - L)       # every video has exactly L frames left
    assert s.common_length() == L
    return s


# -- sign conventions, hand values ----------------------------------------------

def test_signs_single_views_by_hand():
    # 0 deg video, feature 4 px image-right and 3 px down
    r = fuse(_two_frame((4, 3)), [0.0], **OPEN)
    assert r.xyz_px[1, 0] == pytest.approx(4.0) and r.xyz_px[1, 2] == pytest.approx(3.0)
    assert r.xyz_px[1, 1] == pytest.approx(0.0, abs=1e-12)        # one view: its in-plane point
    assert fuse(_two_frame((4, 3)), [0.0], x_sign=-1, **OPEN).xyz_px[1, 0] == pytest.approx(-4.0)
    # 90 deg video, image-right -> +y; flipped -> -y
    r = fuse(_two_frame((4, 3)), [90.0], **OPEN)
    assert r.xyz_px[1, 0] == pytest.approx(0.0, abs=1e-12) and r.xyz_px[1, 1] == pytest.approx(4.0)
    assert fuse(_two_frame((4, 3)), [90.0], flip_y=True, **OPEN).xyz_px[1, 1] == pytest.approx(-4.0)
    # 180 deg: image-right is -x;  270 deg: image-right is -y (unflipped)
    assert fuse(_two_frame((4, 0)), [180.0], **OPEN).xyz_px[1, 0] == pytest.approx(-4.0)
    assert fuse(_two_frame((4, 0)), [270.0], **OPEN).xyz_px[1, 1] == pytest.approx(-4.0)
    # moving up is -z
    assert fuse(_two_frame((0, -2)), [0.0], **OPEN).xyz_px[1, 2] == pytest.approx(-2.0)


@pytest.mark.parametrize("x_positive,flip_y,expect", [
    ("right", False, (4.0, 7.0)), ("left", False, (-4.0, -7.0)),
    ("right", True, (4.0, -7.0)), ("left", True, (-4.0, 7.0)),
])
def test_signs_through_session(x_positive, flip_y, expect):
    # 0 deg moves 4 px right, 90 deg moves 7 px right, both 2 px down, by k=4
    s = _session([0.0, 90.0], L=5, x_positive=x_positive, flip_y=flip_y)
    for k in range(5):
        s.set_click(0, k, 50 + k, 60 + k / 2)
        s.set_click(1, k, 80 + 7 * k / 4, 90 + k / 2)
    r = fuse_session(s, **LS)
    np.testing.assert_allclose(r.xyz_px[4], [*expect, 2.0], atol=1e-12)


# -- fusion maths, hand values ----------------------------------------------------

def test_z_is_mean_of_views():
    r = fuse(_two_frame((0, 1), (0, 2), (0, 6)), [0.0, 60.0, 120.0], **OPEN)
    assert r.xyz_px[1, 2] == pytest.approx(3.0)
    np.testing.assert_allclose(r.depth_residual_px[:, 1], [2, 1, -3])          # z - w
    np.testing.assert_allclose(r.depth_rms_px, [2, 1, 3])                     # k=0 (0 by construction) left out


def test_lateral_least_squares_by_hand():
    # views 0, 90, 45 with u = 1, 2, 3: N = [[1.5, .5], [.5, 1.5]], b = [1 + 3c, 2 + 3c]
    r = fuse(_two_frame((1, 0), (2, 0), (3, 0)), [0.0, 90.0, 45.0], **LS)
    b = np.array([1 + 3 * C45, 2 + 3 * C45])
    x = (1.5 * b[0] - 0.5 * b[1]) / 2
    y = (-0.5 * b[0] + 1.5 * b[1]) / 2
    np.testing.assert_allclose(r.xyz_px[1, :2], [x, y], atol=1e-12)     # 1.31066, 2.31066
    np.testing.assert_allclose(r.lateral_residual_px[:, 1],
                               [x - 1, y - 2, C45 * (x + y) - 3], atol=1e-12)      # a.p - u


def test_angles_above_180_and_nonuniform():
    x, y = 3.0, -4.0
    ang = [0.0, 90.0, 200.0, 300.0, 333.0]
    u = [x * math.cos(math.radians(a)) + y * math.sin(math.radians(a)) for a in ang]
    r = fuse(_two_frame(*[(ui, 1.5) for ui in u]), ang, **LS)
    np.testing.assert_allclose(r.xyz_px[1], [x, y, 1.5], atol=1e-12)


def test_duplicate_and_opposite_angles():
    # 0, 0, 180 are collinear along x; consistent picks give x, and y = 0 (minimum norm / out-of-plane term)
    for kw in (LS, OPEN):
        r = fuse(_two_frame((5, 0), (5, 0), (-5, 0)), [0.0, 0.0, 180.0], **kw)
        assert r.xyz_px[1, 0] == pytest.approx(5.0) and r.xyz_px[1, 1] == pytest.approx(0.0, abs=1e-12)


def test_nearly_parallel_axes():
    # was: min_angle_sep_deg made these NaN; the fit never needs a cut-off (least squares solves them exactly)
    tr = _two_frame((5, 0), (5, 0))
    r = fuse(tr, [0.0, 0.5], **LS)
    assert r.xyz_px[1, 0] == pytest.approx(5.0)
    assert r.xyz_px[1, 1] == pytest.approx(5 * (1 - math.cos(math.radians(0.5))) / math.sin(math.radians(0.5)))
    assert np.isfinite(fuse(tr, [0.0, 0.5], **OPEN).xyz_px).all()


def test_noise_scales_like_sigma_over_sqrt_n():
    # 9 views over 180 deg, stationary feature, iid displacement noise s per view and frame
    # (k=0 held exact so frames are independent samples). N = (9/2) I, so
    # x, y ~ s*sqrt(2/9); z = mean of 9 -> s/3.
    rng = np.random.default_rng(7)
    N, L, s = 9, 20001, 0.7
    ang = np.arange(N) * 180 / N
    tr = rng.normal(0, s, (N, L, 2))
    tr[:, 0] = 0
    rms = np.sqrt(np.mean(fuse(tr, ang, **LS).xyz_px[1:] ** 2, axis=0))
    np.testing.assert_allclose(rms, [s * math.sqrt(2 / 9)] * 2 + [s / 3], rtol=0.03)


def test_fps_is_median_and_sets_time():
    s = _session([0.0, 90.0, 45.0], L=4)
    for i, f in enumerate([25.0, 50.0, 29.97]):
        s.videos[i].fps = f
        for k in range(4):
            s.set_click(i, k, k, k)
    r = fuse_session(s)
    assert r.fps == pytest.approx(29.97)
    np.testing.assert_allclose(r.t_s, np.arange(4) / 29.97)


# -- interpolation / stride -------------------------------------------------------

def test_interpolation_uses_true_knot_spacing_with_off_stride_click():
    s = _session([0.0], L=7, x_positive="right")
    s.set_stride(5)
    assert s.required_indices() == [0, 5, 6]
    for k, px in [(0, 0.0), (1, 10.0), (5, 14.0), (6, 14.0)]:   # k=1 is an extra click
        s.set_click(0, k, 100 + px, 0)
    r = fuse_session(s, smoothing=0.0, closed=False)
    np.testing.assert_allclose(r.xyz_px[:, 0], [0, 10, 11, 12, 13, 14, 14])


@pytest.mark.parametrize("L,stride,expect", [
    (1, 1, [0]), (1, 5, [0]), (2, 5, [0, 1]), (7, 3, [0, 3, 6]), (8, 3, [0, 3, 6, 7]), (5, 100, [0, 4]),
])
def test_required_indices_table(L, stride, expect):
    s = _session([0.0], L=L)
    s.set_stride(stride)
    assert s.required_indices() == expect


def test_common_length_by_hand():
    s = Session(videos=[VideoEntry("/a", frame_count=100), VideoEntry("/b", frame_count=50)])
    s.set_start(0, 10)
    s.set_start(1, 45)
    assert s.common_length() == 5                      # 50 - 45 (frames 45..49)
    s.set_end(0, 19)
    s.set_end(1, 49)
    s.set_use_end_frames(True)
    assert [s.available_length(i) for i in range(2)] == [10, 5]   # 10..19 inclusive, 45..49
    assert s.common_length() == 10                                 # longest marked breath
    assert s.video_frame(0, s.common_length() - 1) == 19           # last slice is its end frame
    assert s.data_length(1) == 5 and s.video_frame(1, s.data_length(1) - 1) == 49   # then its file ends


def test_next_missing_wraps():
    s = _session([0.0], L=5)
    s.set_click(0, 1, 0, 0)
    s.set_click(0, 4, 0, 0)
    assert s.next_missing(0, after=2) == 3
    assert s.next_missing(0, after=3) == 0          # wraps
    for k in (0, 2, 3):
        s.set_click(0, k, 0, 0)
    assert s.next_missing(0) is None


def test_dry_runs_do_not_mutate():
    s = _session([0.0, 90.0], L=5)
    for i in range(2):
        for k in range(5):
            s.set_click(i, k, 0, 0)
    before = s.to_dict()
    assert s.clicks_cleared_by_start(0, 3) == 5 + 0   # 20-3 = 17 >= 5: L unchanged
    assert s.clicks_cleared_by_start(0, 18) == 5 + 3  # L 5 -> 2: video 1 loses k=2,3,4
    assert s.to_dict() == before


def test_start_beyond_frame_count_after_video_info():
    s = Session(videos=[VideoEntry("/a"), VideoEntry("/b", frame_count=100)])
    s.set_start(0, 150)                  # allowed: frame_count not yet known
    s.set_start(1, 0)
    s.videos[0].clicks = {0: (1.0, 2.0), 3: (4.0, 5.0)}
    assert s.set_video_info(0, 100, 30.0) == 2      # decoded count arrives: start + its clicks dropped
    assert s.videos[0].start is None
    assert s.required_indices() == [] and s.common_length() is None
    assert "a: no start frame" in s.problems()


def test_end_beyond_frame_count_is_cleared_and_length_never_nonpositive():
    s = Session(videos=[VideoEntry("/a", frame_count=100)], use_end_frames=True)
    s.set_start(0, 10)
    s.set_end(0, 90)
    s.set_video_info(0, 60, 30.0)
    assert s.videos[0].end is None and s.videos[0].start == 10
    assert s.available_length(0) is None and s.required_indices() == []
    s.use_end_frames = False
    s.videos[0].start = 60                           # forced past the end (e.g. hand-edited file)
    assert s.available_length(0) is None and s.common_length() is None and s.required_indices() == []


def test_set_click_rejects_non_finite():
    s = _session([0.0], L=3)
    for bad in [(math.nan, 1.0), (1.0, math.inf), (-math.inf, 0.0)]:
        with pytest.raises(ValueError):
            s.set_click(0, 1, *bad)
    assert s.videos[0].clicks == {}


@pytest.mark.parametrize("names,expect", [
    (["000_a.mp4", "045_a.mp4", "090_a.mp4"], [0, 45, 90]),          # unique, in range -> filename
    (["000_a.mp4", "000_b.mp4", "090_a.mp4"], [0, 60, 120]),         # duplicate -> fixed 180/3
    (["000_a.mp4", "090_a.mp4", "400_a.mp4"], [0, 60, 120]),         # out of [0, 360) -> fixed
    (["-10_a.mp4", "010_a.mp4"], [0, 90]),                           # negative -> fixed 180/2
])
def test_filename_angles_only_when_unique_and_in_range(tmp_path, names, expect):
    s = Session.from_paths([tmp_path / n for n in names])
    assert sorted(v.angle_deg for v in s.videos) == expect


def test_angle_warnings():
    s = Session(videos=[VideoEntry("/v/a", angle_deg=10), VideoEntry("/v/b", angle_deg=190),
                        VideoEntry("/v/c", angle_deg=100)])
    w = s.angle_warnings()
    assert len(w) == 1 and "a and b share the same axis (10° mod 180°)" in w[0]
    s.videos[0].angle_deg, s.videos[1].angle_deg = 60, 120
    w = s.angle_warnings()
    assert w == ["no video near 0° (closest is 60°): the 0° image-right label is not meaningful"]


@pytest.mark.parametrize("d", [
    [], {"version": 1, "videos": None}, {"version": 1, "videos": [{"angle_deg": 0}]},
    {"version": 1, "videos": [{"path": "/a", "angle_deg": 0, "clicks": {"0": []}}]},
    {"version": 1, "videos": [{"path": "/a", "angle_deg": 0, "start": "12"}]},
    {"version": 1, "videos": [{"path": "/a", "angle_deg": 0, "clicks": {"0": [1, float("nan")]}}]},
    {"version": 1, "videos": [{"path": "/a", "angle_deg": "x"}]},
    {"version": 1, "videos": [], "stage": "bogus"},
    {"version": True, "videos": []},
])
def test_from_dict_rejects_malformed_with_valueerror(d):
    with pytest.raises(ValueError):
        Session.from_dict(d)


# -- export -----------------------------------------------------------------------

def test_export_distinct_axes_and_metadata(tmp_path):
    s = _session([0.0, 90.0, 45.0], L=3, fps=25.0, x_positive="right")
    xyz = np.array([[0, 0, 0], [1.25, -2.5, 4.0], [3.0, 7.0, -11.0]])
    for i, a in enumerate([0.0, 90.0, 45.0]):
        t = math.radians(a)
        for k in range(3):
            s.set_click(i, k, 300 + xyz[k, 0] * math.cos(t) + xyz[k, 1] * math.sin(t), 400 + xyz[k, 2])
    s.videos[1].end = 19
    s.scale.p1, s.scale.p2, s.scale.mm = (10.0, 10.0), (13.0, 14.0), 2.0   # 5 px -> 0.4 mm/px
    r = fuse_session(s, **LS)
    c, j = export(s, r, tmp_path / "out.csv")
    rows = list(csv.DictReader(c.open()))
    assert len(rows) == 3
    for k, row in enumerate(rows):
        assert int(row["frame"]) == k and float(row["t_s"]) == pytest.approx(k / 25.0) and row["n_views"] == "3"
        got_px = [float(row[c]) for c in ("x_px", "y_px", "z_px")]
        got_mm = [float(row[c]) for c in ("x_mm", "y_mm", "z_mm")]
        np.testing.assert_allclose(got_px, xyz[k], atol=1e-5)
        np.testing.assert_allclose(got_mm, xyz[k] * 0.4, atol=1e-5)
    d = json.loads(j.read_text())
    assert d["scale"]["mm_per_px"] == pytest.approx(0.4)
    assert [v["used_in_fusion"] for v in d["videos"]] == [True, True, True]
    assert d["videos"][1]["end"] is None            # ends disabled -> not reported
    assert d["fps"] == 25.0
    r2 = fuse_session(Session.from_dict(d["session"]), **LS)
    np.testing.assert_allclose(r2.xyz_mm, r.xyz_mm)


def test_export_csv_precision(tmp_path):
    s = _session([0.0], L=2, x_positive="right")
    s.set_click(0, 0, 0.0, 0.0)
    s.set_click(0, 1, 1234.5678, 0.001234)
    c, _ = export(s, fuse_session(s, closed=False), tmp_path / "p.csv")
    row = list(csv.DictReader(c.open()))[1]
    assert float(row["x_px"]) == pytest.approx(1234.5678, abs=0.01)
    assert float(row["z_px"]) == pytest.approx(0.001234, rel=1e-4)


def test_export_used_flag_false_for_incomplete(tmp_path):
    s = _session([0.0, 90.0], L=3, x_positive="right")
    for k in range(3):
        s.set_click(0, k, k, k)
    s.set_click(1, 0, 0, 0)
    _, j = export(s, fuse_session(s), tmp_path / "u.csv")
    assert [v["used_in_fusion"] for v in json.loads(j.read_text())["videos"]] == [True, False]


def test_load_after_moving_session_and_videos(tmp_path):
    a = tmp_path / "a"
    (a / "vids").mkdir(parents=True)
    for n in ("000_x.mp4", "090_x.mp4"):
        (a / "vids" / n).write_bytes(b"")
    s = Session.from_paths(sorted((a / "vids").iterdir()))
    s.save(a / "s.json")
    b = tmp_path / "b"
    a.rename(b)
    s2 = Session.load(b / "s.json")
    assert s2.missing_files() == []
    assert [Path(v.path).parent for v in s2.videos] == [(b / "vids").resolve()] * 2


# -- video ------------------------------------------------------------------------

VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))


@pytest.mark.slow
@pytest.mark.skipif(not VIDEOS, reason="example videos missing")
@pytest.mark.parametrize("path", VIDEOS, ids=lambda p: p.name)
def test_video_frames_match_sequential_decode(path):
    import cv2
    from pigmotion.video import FrameCache, VideoSource

    cap = cv2.VideoCapture(str(path))
    ref = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ref.append(hashlib.md5(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes()).hexdigest())
    cap.release()
    n = len(ref)
    # 1-frame cache: every request is a real decode (seek or forward), never a cache hit.
    # 158 is the second keyframe in these files (ffprobe); n-1 is the last frame.
    order = [n - 1, 158, 157, 159, 150, 166, 165, 0, n - 2, n - 1, 1, 80, 79, 160, 140, 8, n - 10]
    order += list(np.random.default_rng(len(path.name) + n).integers(0, n, 25))
    with VideoSource(path, cache=FrameCache(1)) as vs:
        assert vs.frame_count == n
        for i in order:
            assert hashlib.md5(vs.get_frame(int(i)).tobytes()).hexdigest() == ref[i], f"frame {i}"
        assert vs.stats["hits"] <= 2 and vs.stats["seek_failures"] == 0


@pytest.mark.skipif(not VIDEOS, reason="example videos missing")
def test_video_cache_keys_consistent_across_keyframe():
    """Frames stored while decoding forward/backfilling are cached under the right index."""
    import cv2
    from pigmotion.video import FrameCache, VideoSource

    path = VIDEOS[0]
    cap = cv2.VideoCapture(str(path))
    ref = {}
    for j in range(170):
        ok, f = cap.read()
        if 145 <= j:
            ref[j] = hashlib.md5(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    cap.release()
    with VideoSource(path, cache=FrameCache(256 * 1024**2)) as vs:
        vs.get_frame(160)                       # seek + backfill 152..160 across keyframe 158
        vs.get_frame(169)                       # forward decode 161..169
        vs.get_frame(147)                       # seek + backfill 147
        hits0 = vs.stats["hits"]
        for j in range(152, 170):               # all of these must now be cache hits
            assert hashlib.md5(vs.get_frame(j).tobytes()).hexdigest() == ref[j], f"cached frame {j}"
        assert vs.stats["hits"] - hits0 == 18
