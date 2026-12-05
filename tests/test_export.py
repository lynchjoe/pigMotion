import csv
import json

import numpy as np

from pigmotion.export import export
from pigmotion.fusion import fuse_session
from pigmotion.session import Session, VideoEntry


def _session(scale: bool):
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=2, frame_count=7, fps=30.0)
                        for a in (0, 90)])
    s.x_positive = "right"
    for i in range(2):
        for k in range(5):
            s.set_click(i, k, 100 + k * (i + 1), 50 + k * (3 + 2 * i))   # u = k, 2k; z = mean(3k, 5k) = 4k
    if scale:
        s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (6, 8), 2.5        # 10 px -> 0.25 mm/px
    return s


LS = dict(smoothing=0.0, mu=0.0, closed=False)   # the 5-frame fixture ends displaced


def test_export_with_scale(tmp_path):
    s = _session(True)
    r = fuse_session(s, **LS)
    c, j = export(s, r, tmp_path / "traj.csv")
    rows = list(csv.reader(c.open()))
    assert rows[0] == ["frame", "t_s", "x_px", "y_px", "z_px", "x_mm", "y_mm", "z_mm", "n_views"]
    assert len(rows) == 6
    assert [float(x) for x in rows[3][2:]] == [2, 4, 8, 0.5, 1.0, 2.0, 2]
    d = json.loads(j.read_text())
    assert d["scale"]["mm_per_px"] == 0.25
    assert d["videos"][1]["clicks"]["4"] == [108.0, 70.0]
    assert d["conventions"]["x_sign"] == 1 and d["residuals"]["used_videos"] == [0, 1]
    f = d["fusion"]
    assert f["method"] == "smoothed-fit-dead-zone" and f["smoothing_s4"] == 0.0 and f["slice_mm"] == 3.0
    assert len(f["half_extent_px"]) == len(f["mu"]) == 2 and not f["feature_width_measured"]
    np.testing.assert_allclose(f["half_extent_px"], [s.half_extent_px(i) for i in range(2)])
    assert f["pull_iterations"] == r.pull_iterations
    assert d["videos"][0]["hidden"] == [] and d["videos"][0]["feature_width_px"] is None
    # fusion can be redone from the JSON
    r2 = fuse_session(Session.from_dict(d["session"]), **LS)
    np.testing.assert_allclose(r2.xyz_px, r.xyz_px)


def test_export_without_scale_and_nan(tmp_path):
    s = _session(False)
    s.remove_click(1, 4)   # video 90 incomplete -> left out
    s.set_hidden(0, 2)
    s.set_hidden(0, 3)     # video 0: no position at k = 2, 3 -> bridged, n_views 0
    r = fuse_session(s, closed=False)
    c, _ = export(s, r, tmp_path / "t.csv")
    rows = list(csv.reader(c.open()))
    assert rows[0] == ["frame", "t_s", "x_px", "y_px", "z_px", "n_views"]
    vals = np.array([[float(x) for x in row[2:5]] for row in rows[1:]])
    np.testing.assert_allclose(vals, [[k, 0, 3 * k] for k in range(5)], atol=1e-6)   # one view, linear: exact
    assert [row[5] for row in rows[1:]] == ["1", "1", "0", "0", "1"] and r.bridged_frames() == [2, 3]
