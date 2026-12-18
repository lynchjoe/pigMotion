"""Orientation as two labels: where the right side of the image points at 0 deg (+x, -x, +y or -y) and on the
video closest to 90 deg (the other axis). Session.right_side / set_right_sides, fusion ref_axis, the page."""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pigmotion.fusion import fuse_session
from pigmotion.session import Session, Stage, VideoEntry

VEC = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
PAIRS = [(a, b) for a, b in itertools.product(VEC, VEC) if a[1] != b[1]]      # the 8 orientations


def session(angles, L=40):
    return Session(videos=[VideoEntry(path=f"/v/{a:03g}.mp4", angle_deg=float(a), start=0, frame_count=L, fps=30.0)
                           for a in angles])


@pytest.mark.parametrize("r0,r90", PAIRS)
def test_fusion_recovers_the_world_path_in_every_orientation(r0, r90):
    """Clicks built from the labels alone (image-right at t = cos t * right_0 + sin t * right_90) fuse back to
    the world path; the labels survive a save."""
    s = session([0, 45, 90, 135])
    s.set_right_sides(r0, r90)
    back = Session.from_dict(json.loads(json.dumps(s.to_dict())))
    assert (back.right_side(0), back.right_side(90), back.ref_axis) == (r0, r90, r0[1])
    ph = 2 * np.pi * np.arange(40) / 39
    xyz = np.column_stack([20 * (1 - np.cos(ph)), 7 * np.sin(ph), 9 * (1 - np.cos(ph))])
    for i, v in enumerate(s.videos):
        t = math.radians(v.angle_deg)
        right = math.cos(t) * np.array(VEC[r0]) + math.sin(t) * np.array(VEC[r90])
        for k in range(40):
            s.set_click(i, k, 500 + right @ xyz[k, :2], 400 + xyz[k, 2])
    np.testing.assert_allclose(fuse_session(s, smoothing=0.0, mu=0.0, closed=False).xyz_px, xyz, atol=1e-9)


def test_second_label_from_the_video_closest_to_90():
    """Without a 90 deg video, the side the right edge leans to at any angle off 0 / 180 fixes the same thing."""
    assert session([0, 30, 70, 150]).perpendicular_video_index() == 2
    assert session([0, 180]).perpendicular_video_index() is None
    for (r0, r90), angle in itertools.product(PAIRS, (60, 135, 250)):
        want = session([0, 90])
        want.set_right_sides(r0, r90)
        s = session([0, angle])
        s.set_right_sides(r0, want.right_side(angle), angle)
        assert (s.right_side(0), s.right_side(90)) == (r0, r90)


def test_old_sessions_keep_their_meaning():
    """No ref_axis in the file: the 0 deg image lies along x, as before."""
    for xp, flip, r0, r90 in (("right", False, "+x", "+y"), ("right", True, "+x", "-y"),
                              ("left", False, "-x", "-y"), ("left", True, "-x", "+y")):
        d = session([0, 90]).to_dict()
        del d["ref_axis"]
        d.update(x_positive=xp, flip_y=flip)
        s = Session.from_dict(d)
        assert (s.ref_axis, s.right_side(0), s.right_side(90)) == ("x", r0, r90)


VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))


@pytest.mark.skipif(len(VIDEOS) < 5, reason="example videos missing")
def test_page_asks_both_questions(win, tmp_path):
    from pigmotion.gui.walkthrough import settle
    win.ctrl.new_session(VIDEOS[:5], spacing_deg=20.0, path=tmp_path / "o.session.json")   # 0 .. 80 deg
    settle(win)
    assert win.goto(Stage.ORIENT)
    s, op = win.ctrl.session, win.pages[Stage.ORIENT]
    assert op.q0.value() is None and not op.q1.buttons["+"].isEnabled() and "80°" in op.perp_lbl.full_text()
    op.q0.buttons["+y"].click()
    assert [op.q1.buttons[k].text() for k in "+-"] == ["+x", "−x"] and op.q1.buttons["-"].isEnabled()
    assert op.q1.value() is None and not win.ctrl.stage_status()[Stage.ORIENT][1]      # 2 has no default
    assert "second image-right direction not labelled" in s.problems()
    op.q1.buttons["+"].click()                           # the value flip_y already had: still an answer
    assert win.ctrl.stage_status()[Stage.ORIENT][1] and s.right_side(90) == "+x"
    op.q1.buttons["-"].click()
    assert (s.right_side(0), s.right_side(80), s.right_side(90)) == ("+y", "-x", "-x")
    op.show_view(1)                                      # the 80° image: clicking its right badge = "+x is here"
    assert (op.canvas.axis, op.canvas.x_positive) == ("x", "left")
    op._pick("right")
    assert s.right_side(90) == "+x" and op.q1.value() == "+"
    assert op.state_lbl.text() == "Image-right is +y at 0°, +x at 90°."
    op.q0.buttons["-y"].click()                          # the answers are independent: 2 stays +x
    assert (s.right_side(0), s.right_side(90)) == ("-y", "+x")
    op.q0.buttons["+y"].click()
    assert Session.load(win.ctrl.path).right_side(90) == "+x"                                # autosaved
