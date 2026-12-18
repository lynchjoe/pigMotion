"""Offscreen GUI smoke tests: full walkthrough to an exported CSV, session resume, missing files."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, QSettings, QStandardPaths, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pigmotion.gui.walkthrough import (DEMO_STARTS, click_videos, export_csv, label_orientation, mark_starts, pump,  # noqa: E402
                                       settle, wait_until)
from pigmotion.session import Session, Stage  # noqa: E402

VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
needs_videos = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")


def _videos(n):
    return [str(p) for p in VIDEOS[:n]]


@needs_videos
def test_full_walkthrough_exports_csv(win, tmp_path):
    sess = tmp_path / "w.session.json"
    win.ctrl.new_session(_videos(3), spacing_deg=20.0, path=sess)
    settle(win)
    assert win.goto(Stage.START)
    # keyboard path: → steps one frame, M marks
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(DEMO_STARTS[0] - 1)
    QTest.keyClick(sp.view, Qt.Key_Right)
    assert sp.pos == DEMO_STARTS[0]
    QTest.keyClick(sp.view, Qt.Key_M)
    assert win.ctrl.session.videos[0].start == DEMO_STARTS[0]
    mark_starts(win, [1, 2])
    assert win.goto(Stage.END)                       # default: crop to shortest
    s = win.ctrl.session
    L = s.common_length()
    assert L == min(v.frame_count - v.start for v in s.videos)
    s.set_stride(40)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    # one real mouse click on the canvas places a point and auto-advances
    settle(win, cp.canvas)
    before = cp.idx
    QTest.mouseClick(cp.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(cp.canvas.width() // 2, cp.canvas.height() // 2))
    assert cp.idx == before + 1 and 0 in s.videos[0].clicks
    cp.undo()
    assert 0 not in s.videos[0].clicks
    click_videos(win, [0, 1, 2], noise_px=0.0)
    assert s.click_progress()[0] == s.click_progress()[1]
    assert [v.angle_deg for v in s.videos] == [0, 20, 40]
    win.goto(Stage.ORIENT)
    label_orientation(win)
    win.goto(Stage.SCALE)
    win.pages[Stage.SCALE].set_points((1427.0, 147.0), (1427.0, 707.0), 10.0, "cm")
    assert s.scale.mm_per_px == pytest.approx(100 / 560)
    # per-frame fit (no smoothing) with mu at its floor via a huge slice: ~1e-3 relative bias left
    s.smoothing, s.slice_mm = 0.0, 1e5
    out = export_csv(win, tmp_path / "traj.csv")
    assert out is not None
    rows = list(csv.reader(open(out[0])))
    assert rows[0] == ["frame", "t_s", "x_px", "y_px", "z_px", "x_mm", "y_mm", "z_mm", "n_views"]
    assert len(rows) == L + 1
    assert all(c != "" for c in rows[-1]) and rows[-1][-1] == "3"
    # ground truth of walkthrough.synthetic_click, written out independently of the fusion code:
    # displacement from k=0 of x = 28 sin(ph), y = 14 (1 - cos ph), z = 46 sin(ph / 2), ph = 2 pi k / (L - 1)
    def truth(k):
        ph = 2 * math.pi * k / (L - 1)
        return np.array([28 * math.sin(ph), 14 * (1 - math.cos(ph)), 46 * math.sin(ph / 2)])
    req = s.required_indices()
    assert req[:3] == [0, 40, 80] and req[-1] == L - 1
    data = {int(r[0]): np.array([float(c) for c in r[2:]]) for r in rows[1:]}
    for k in req:                                    # knots: up to click rounding and the mu-floor bias
        np.testing.assert_allclose(data[k][:3], truth(k), atol=0.15)
        np.testing.assert_allclose(data[k][3:6], truth(k) * 100 / 560, atol=0.15 * 100 / 560)
    # between knots the clicks are interpolated linearly, so a midpoint is the chord, not the curve: against the
    # synthetic truth it may be off by at most the chord error (stride^2 / 8) * max|truth''| per axis, plus the
    # knot tolerance above
    kk = np.arange(L)
    curv = np.abs(np.diff(np.array([truth(k) for k in kk]), 2, axis=0)).max(axis=0)   # max |truth''| per frame^2
    for k in (20, 60):
        np.testing.assert_array_less(np.abs(data[k][:3] - truth(k)), 40 ** 2 / 8 * curv + 0.15)
        np.testing.assert_allclose(data[k][:3], (data[k - 20][:3] + data[k + 20][:3]) / 2, atol=1e-4)  # chord
    meta = json.loads(out[1].read_text())
    assert meta["common_length"] == L
    # autosave holds everything, including the stage
    saved = Session.load(sess)
    assert saved.stage == Stage.EXPORT and saved.x_positive == "right"
    assert saved.videos[2].clicks == s.videos[2].clicks


@needs_videos
def test_reopen_restores_stage(win, tmp_path):
    s = Session.from_paths(_videos(2), spacing_deg=90.0)
    for v, st in zip(s.videos, (5, 9)):
        v.start = st
    s.set_angle(1, 75.0)
    s.stride = 10
    s.x_positive, s.flip_y = "left", True
    s.videos[0].clicks = {0: (600.5, 400.25), 10: (603.0, 404.0)}
    s.videos[1].clicks = {0: (700.0, 500.0)}
    s.stage = Stage.CLICK
    p = tmp_path / "r.session.json"
    s.save(p)
    assert win.open_session(p)
    wait_until(lambda: win.current_page().stage == Stage.CLICK, 20, "resume to click stage")
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    r = win.ctrl.session
    # frame counts 287, 284 -> L = min(287 - 5, 284 - 9) = 275; required 0, 10, ..., 270, 274
    assert r.common_length() == 275 and r.stride == 10 and cp.stride.value() == 10
    assert r.required_indices()[-2:] == [270, 274]
    assert [v.angle_deg for v in r.videos] == [0.0, 75.0] and (r.x_positive, r.flip_y) == ("left", True)
    assert r.videos[0].clicks == {0: (600.5, 400.25), 10: (603.0, 404.0)} and r.videos[1].clicks == {0: (700.0, 500.0)}
    assert cp.seq[cp.idx] == (0, 20)                 # first unclicked required pick
    assert "frame 25" in cp.canvas.caption           # start 5 + k 20
    assert cp.canvas.point is None and (cp.canvas.ghost.x(), cp.canvas.ghost.y()) == (603.0, 404.0)
    assert cp.prog_lbl.text() == "pick 3/29 · 3/58 done"


def test_missing_video_is_reported(win, tmp_path):
    s = Session.from_paths([str(tmp_path / "000_gone.mp4"), str(tmp_path / "020_gone.mp4")])
    s.videos[0].clicks = {}
    p = tmp_path / "m.session.json"
    s.save(p)
    assert win.open_session(p)
    settle(win)
    assert win.ctrl.state(0) == "missing"
    assert win.current_page().stage == Stage.IMPORT
    assert not win.ctrl.stage_status()[Stage.START][0]
    imp = win.pages[Stage.IMPORT]
    assert "Missing" in imp.table.item(0, 6).text()


def test_theme_toggle(app):
    from pigmotion.gui import theme
    from pigmotion.gui.plots import TracePlot
    from pigmotion.gui.widgets import Stepper
    plot, step = TracePlot(), Stepper(["A", "B"])
    plot.resize(200, 120)
    step.resize(300, 52)

    def px(w, x, y):
        return w.grab().toImage().pixelColor(x, y).name().upper()
    m = theme.manager()
    m.set_mode("light")
    assert m.name == "light"
    assert px(plot, 3, 3) == theme.TOKENS["light"]["plot_bg"]
    assert app.palette().window().color().name().upper() == theme.TOKENS["light"]["bg"]
    m.toggle()
    assert m.name == "dark" and QSettings().value("theme") == "dark"
    assert px(plot, 3, 3) == theme.TOKENS["dark"]["plot_bg"]        # custom-painted widget follows
    assert app.palette().window().color().name().upper() == theme.TOKENS["dark"]["bg"]
    # stepper's current-step pill uses accent_soft from the active theme
    step.set_state(0, [True, True], [False, False], ["", ""])
    r = step._rects()[0]
    assert px(step, int(r.right() - 2), int(r.center().y())) == theme.TOKENS["dark"]["accent_soft"]
