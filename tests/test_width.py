"""Feature-width step: angle interpolation, h_i, persistence and clearing, and the GUI page."""
import json
import math
from pathlib import Path

import pytest

from pigmotion.session import (DEFAULT_FEATURE_WIDTH_MM, NOMINAL_MM_PER_PX, Session, Stage, VideoEntry,
                               interp_periodic)

VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))


def test_interp_periodic():
    assert interp_periodic([40.0], [12.0], 130.0) == 12.0                    # one measured video: constant
    assert interp_periodic([0.0, 90.0], [2.0, 4.0], 45.0) == pytest.approx(3.0)
    assert interp_periodic([0.0, 90.0], [2.0, 4.0], 135.0) == pytest.approx(3.0)   # 90 -> 180 (= 0)
    assert interp_periodic([10.0, 170.0], [2.0, 4.0], 0.0) == pytest.approx(3.0)   # wraps through 180
    assert interp_periodic([10.0, 170.0], [2.0, 4.0], 175.0) == pytest.approx(3.5)
    assert interp_periodic([10.0, 170.0], [2.0, 4.0], 190.0) == pytest.approx(2.0)  # period 180
    assert interp_periodic([20.0, 200.0, 100.0], [2.0, 4.0, 9.0], 20.0) == pytest.approx(3.0)   # same axis: mean
    with pytest.raises(ValueError):
        interp_periodic([], [], 0.0)


def _s():
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=0, frame_count=20) for a in (0, 40, 90)])
    return s


def test_half_extent_uses_width_at_theta_plus_90_and_slice():
    s = _s()
    f0 = DEFAULT_FEATURE_WIDTH_MM / NOMINAL_MM_PER_PX / 2                    # nothing measured: default
    sl = s.slice_mm / NOMINAL_MM_PER_PX / 2
    assert s.half_extent_px(0) == pytest.approx(math.hypot(f0, sl))
    s.set_width(2, (100.0, 50.0), (140.0, 55.0))                               # 90 deg sees 40 px (x only)
    assert s.videos[2].width_px == 40.0 and s.measured_widths() == [2]
    assert s.half_extent_px(0) == pytest.approx(math.hypot(20, sl))           # 0 + 90 -> the 90-deg width
    s.set_width(0, (0.0, 0.0), (10.0, 99.0))                                   # 0 deg: 10 px
    assert s.half_extent_px(2) == pytest.approx(math.hypot(5, sl))            # 90 + 90 = 180 -> 0 deg
    assert s.half_extent_px(1) == pytest.approx(math.hypot(interp_periodic([0, 90], [10, 40], 130) / 2, sl))
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 100), 10.0                # 0.1 mm/px
    assert s.half_extent_px(2) == pytest.approx(math.hypot(5, s.slice_mm / 0.1 / 2))
    s.slice_mm = 0.0
    assert s.half_extent_px(2) == pytest.approx(5.0)


def test_width_persists_clears_on_start_and_survives_stride(tmp_path):
    s = _s()
    s.set_width(1, (1.0, 2.0), (31.0, 2.0))
    s.smoothing, s.slice_mm = 2e-4, 4.5
    p = tmp_path / "w.session.json"
    s.save(p)
    t = Session.load(p)
    assert t == s and t.videos[1].width_px == 30.0 and (t.smoothing, t.slice_mm) == (2e-4, 4.5)
    d = json.loads(p.read_text())
    for v in d["videos"]:
        del v["width"]
    del d["smoothing"], d["slice_mm"]
    old = Session.from_dict(d)                                                 # older files load with defaults
    assert old.videos[1].width is None and old.slice_mm == 3.0
    d["videos"][0]["width"] = [[1, 2]]
    with pytest.raises(ValueError):
        Session.from_dict(d)
    s.set_stride(5)
    assert s.videos[1].width is not None
    s.set_start(0, 1)
    assert s.videos[1].width is not None                                       # other videos keep theirs
    s.set_start(1, 2)
    assert s.videos[1].width is None                                           # slice 0 moved
    with pytest.raises(ValueError):
        s.set_width(0, (math.nan, 0.0), (1.0, 1.0))


@pytest.mark.skipif(not VIDEOS, reason="example videos missing")
def test_width_page_measures_and_advances(win, tmp_path):
    from pigmotion.gui.walkthrough import DEMO_STARTS, mark_starts, settle
    win.ctrl.new_session([str(p) for p in VIDEOS[:3]], spacing_deg=20.0, path=tmp_path / "w.session.json")
    settle(win)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    s = win.ctrl.session
    assert win.goto(Stage.WIDTH)                                               # optional step, reachable
    wp = win.pages[Stage.WIDTH]
    assert wp.cur == 0 and "frame %d" % DEMO_STARTS[0] in wp.canvas.caption
    # two real clicks on the canvas: left edge, right edge (the second one is a drag-release of point 2)
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    settle(win, wp.canvas)
    c = wp.canvas
    q1 = c.to_widget(QPointF(600.0, 500.0)).toPoint()
    q2 = c.to_widget(QPointF(660.0, 520.0)).toPoint()
    want = abs(round(c.to_image(QPointF(q2)).x(), 2) - round(c.to_image(QPointF(q1)).x(), 2))
    for q in (q1, q2):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
    assert s.videos[0].width_px == pytest.approx(want, abs=0.011) and 55 < want < 65
    assert wp.cur == 1                                                         # auto-advance to the next
    assert wp.table.item(0, 1).text() == f"{s.videos[0].width_px:.1f}"
    wp.load(0)
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, QPoint(c.width() // 2, (c.height() + c.STRIP) // 2))
    assert s.videos[0].width_px == pytest.approx(want, abs=0.011)                # a third click never resets
    wp.set_points((600.0, 500.0), (642.0, 520.0))
    assert s.videos[0].width_px == 42.0 and wp.table.item(0, 1).text() == "42.0"
    wp.load(1)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    from PySide6.QtCore import QPointF
    wp.canvas.p1, wp.canvas.p2 = QPointF(10, 10), QPointF(30, 10)
    wp._points_changed()
    assert wp.cur == 2
    wp.canvas.ignoredClick.emit()                                              # third click: never resets
    assert msgs[-1].startswith("Both edges are set")
    wp.load(0)
    wp._clear()
    assert s.videos[0].width is None and wp.cur == 0
    assert win.ctrl.stage_status()[Stage.WIDTH][1] is False
