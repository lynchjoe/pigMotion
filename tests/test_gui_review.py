"""GUI tests driven through real Qt input events, with hand-computed expectations.

Gaps closed vs tests/test_gui.py: widget->image mapping under zoom/pan (and DPR 2),
click attribution while a frame is still decoding, start/end marks via keys,
re-pick from the stack + discard confirmation (Yes and Cancel), undo of drag/place,
stride spinbox, end-mode toggle, orientation badge -> exported x sign, scale clicks
-> mm columns, results table == CSV == live panel, reopen restoring picks on canvas.
"""
import csv
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, QSettings, QStandardPaths, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from pigmotion.gui.walkthrough import label_orientation, pump, settle, wait_until  # noqa: E402
from pigmotion.session import Session, Stage  # noqa: E402

VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
pytestmark = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")
ANGLES = (0.0, 90.0, 45.0)           # hand-solvable geometry, set as custom angles
STARTS = (10, 20, 5)                 # frame counts 287, 284, 289 -> L = min(277, 264, 284) = 264


from conftest import close_leftover_dialogs as _close_leftover_dialogs  # noqa: E402

# `app` (session-scoped, isolated settings) comes from conftest.py.


@pytest.fixture
def win(app, tmp_path):
    from pigmotion.gui import app as appmod
    from pigmotion.gui.mainwindow import MainWindow
    appmod.ERRORS.clear()
    _close_leftover_dialogs()
    w = MainWindow()
    w.resize(1280, 800)
    w.show()
    pump(20)
    w.ctrl.new_session([str(p) for p in VIDEOS[:3]], path=tmp_path / "t.session.json")
    settle(w)
    for i, a in enumerate(ANGLES):
        w.ctrl.session.set_angle(i, a)
    w.ctrl.commit("angles")
    yield w
    _close_leftover_dialogs()
    w.ctrl.last_save_ok = True
    w.close()
    pump(20)
    w.deleteLater()                  # closed windows would otherwise be restyled on every theme switch
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert appmod.ERRORS == [], appmod.ERRORS


@pytest.fixture
def answer(monkeypatch):
    """Scripted answers for every confirmation dialog; records the questions asked.

    Patches QMessageBox.exec, so the app's real widgets.confirm() runs (custom verb buttons,
    AcceptRole/RejectRole) and the answer goes through its clickedButton() check. QMessageBox.question
    is patched too so a regression back to the static helper cannot block.
    """
    asked: list[str] = []
    replies: list = []

    def _yes():
        return (replies.pop(0) if replies else QMessageBox.Yes) == QMessageBox.Yes

    def question(*a, **k):
        asked.append(a[2] if len(a) > 2 else "")
        return QMessageBox.Yes if _yes() else QMessageBox.Cancel

    def exec_(box):
        asked.append(box.text())
        roles = (QMessageBox.AcceptRole, QMessageBox.YesRole) if _yes() else (QMessageBox.RejectRole, QMessageBox.NoRole)
        for b in box.buttons():
            if box.buttonRole(b) in roles:
                b.click()
                break
        return 0
    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "exec", exec_)
    return asked, replies


def _key(w, key, mod=Qt.NoModifier):
    QTest.keyClick(w, key, mod)
    pump(5)


def _mark_starts_with_keys(win):
    sp = win.pages[Stage.START]
    assert win.goto(Stage.START)
    for i, f in enumerate(STARTS):
        sp.load(i)
        _key(sp.view, Qt.Key_Home)
        for _ in range(f // 10):
            _key(sp.view, Qt.Key_Right, Qt.ShiftModifier)
        for _ in range(f % 10):
            _key(sp.view, Qt.Key_Right)
        assert sp.pos == f
        _key(sp.view, Qt.Key_M)
    assert [v.start for v in win.ctrl.session.videos] == list(STARTS)


def _to_click(win, stride):
    _mark_starts_with_keys(win)
    assert win.goto(Stage.END)
    assert win.ctrl.session.common_length() == 264
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    cp.stride.setFocus()
    cp.stride.selectAll()
    QTest.keyClicks(cp.stride, str(stride))
    pump(5)
    assert win.ctrl.session.stride == stride
    settle(win, cp.canvas)
    return cp


def _pattern(w, h):
    """Image whose colour encodes its own pixel coordinate: x = R + 256*(B&15), y = G + 256*(B>>4)."""
    from PySide6.QtGui import QImage
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.empty((h, w, 3), np.uint8)
    a[..., 0], a[..., 1] = xx & 255, yy & 255
    a[..., 2] = ((xx >> 8) & 15) | (((yy >> 8) & 15) << 4)
    a = np.ascontiguousarray(a)
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def _drawn_pixel(view, q):
    """Image pixel actually painted at widget point q (read back from a screen grab)."""
    img = view.grab().toImage()
    dpr = img.devicePixelRatio()
    c = img.pixelColor(int(q.x() * dpr), int(q.y() * dpr))
    return c.red() + 256 * (c.blue() & 15), c.green() + 256 * (c.blue() >> 4)


def _assert_click_hits_drawn_pixel(drawn, stored, tol):
    """The stored image coordinate must be the pixel drawn under the cursor (independent of to_image)."""
    dx, dy = drawn
    assert abs(stored[0] - (dx + 0.5)) <= tol and abs(stored[1] - (dy + 0.5)) <= tol, (stored, (dx, dy))


def _widget_for(view, img_xy):
    w = view.to_widget(QPointF(*img_xy))
    return QPoint(round(w.x()), round(w.y()))


def _mapped(view, q):
    p = view.to_image(QPointF(q))
    return (round(p.x(), 2), round(p.y(), 2))


def _click_canvas(cp, target_img):
    """Mouse-click at the widget pixel nearest target_img; return what the view maps it to."""
    q = _widget_for(cp.canvas, target_img)
    exp = _mapped(cp.canvas, q)
    QTest.mouseClick(cp.canvas, Qt.LeftButton, Qt.NoModifier, q)
    pump(5)
    return exp


def _show_pattern(cp):
    size = cp.canvas.image_size()
    cp.canvas.set_image(_pattern(size.width(), size.height()))
    cp.canvas.repaint()


# -- start / end marks -------------------------------------------------------------

def test_end_marks_via_keys_and_length(win, answer):
    _mark_starts_with_keys(win)
    assert win.goto(Stage.END)
    ep = win.pages[Stage.END]
    QTest.mouseClick(ep.choice.buttons["pick"], Qt.LeftButton)
    pump(5)
    assert win.ctrl.session.use_end_frames
    ends = (110, 140, 95)
    for i, e in enumerate(ends):
        ep.load(i)
        d = e - ep.pos                                 # wherever the playhead opens, step there by keys
        key = Qt.Key_Right if d > 0 else Qt.Key_Left
        for _ in range(abs(d) // 10):
            _key(ep.view, key, Qt.ShiftModifier)
        for _ in range(abs(d) % 10):
            _key(ep.view, key)
        assert ep.pos == e
        _key(ep.view, Qt.Key_Return)
    s = win.ctrl.session
    assert [v.end for v in s.videos] == list(ends)
    assert s.common_length() == 121                    # max(101, 121, 91): inclusive end, longest breath
    assert s.video_frame(1, s.common_length() - 1) == 140
    assert s.data_length(2) == 121                     # video 2 plays on past its end mark (95)


# -- click page: coordinate mapping, attribution, undo ------------------------------
# Mapping is checked against what is *painted* under the cursor (a coordinate-encoding image
# read back from grab()), so it is independent of ImageView.to_image and of page layout.

def test_click_lands_on_drawn_pixel_at_fit(win):
    cp = _to_click(win, 50)
    _show_pattern(cp)
    i, k = cp.seq[cp.idx]
    c = cp.canvas
    q = QPoint(c.width() // 2 + 17, c.height() // 2 - 11)
    drawn = _drawn_pixel(c, q)                            # before clicking: no marker/crosshair yet
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
    pump(5)
    stored = win.ctrl.session.videos[i].clicks[k]
    _assert_click_hits_drawn_pixel(drawn, stored, tol=3.0)   # downscaled + smoothed: a few px


def test_click_lands_on_drawn_pixel_under_zoom_and_pan(win):
    cp = _to_click(win, 50)
    c = cp.canvas
    from PySide6.QtWidgets import QToolButton
    zin = [b for b in c.findChildren(QToolButton) if b.toolTip().startswith("Zoom in")]
    assert zin
    for _ in range(4):                                    # >= 2x: nearest-neighbour, 1 px exact
        QTest.mouseClick(zin[0], Qt.LeftButton)
    a, b = QPoint(c.width() // 2, c.height() // 2), QPoint(c.width() // 2 + 37, c.height() // 2 - 23)
    before = c.to_image(QPointF(a))
    QTest.mousePress(c, Qt.RightButton, Qt.NoModifier, a)
    QTest.mouseMove(c, b)
    QTest.mouseRelease(c, Qt.RightButton, Qt.NoModifier, b)
    pump(5)
    after = c.to_image(QPointF(b))
    assert (after.x(), after.y()) == pytest.approx((before.x(), before.y()), abs=1e-6)  # content followed the drag
    assert c.scale() >= 2.0
    _show_pattern(cp)
    i, k = cp.seq[cp.idx]
    q = QPoint(c.width() // 2 - 61, c.height() // 2 + 29)
    drawn = _drawn_pixel(c, q)
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
    pump(5)
    _assert_click_hits_drawn_pixel(drawn, win.ctrl.session.videos[i].clicks[k], tol=0.51 + 1 / c.scale())


def test_click_while_decoding_goes_to_shown_slice(win):
    cp = _to_click(win, 50)
    s = win.ctrl.session
    cp.go(len(cp.seq) - 1)                         # last slice of last video: not cached yet
    i, k = cp.seq[cp.idx]
    assert f"frame {s.video_frame(i, k)}" in cp.canvas.caption
    low = cp.canvas.low_res
    assert low, "precondition: frame still decoding (thumbnail shown)"
    exp = _click_canvas(cp, (640.0, 480.0))        # may land on the thumbnail; mapping is full-res
    assert s.videos[i].clicks.get(k) == pytest.approx(exp, abs=0.011), f"low_res={low}"
    # a late frame of the video now shown, but for a different slice, must not replace the canvas
    si, sk = cp.seq[cp.idx]
    stale = s.video_frame(si, sk) + 1
    before = cp.canvas._img
    from PySide6.QtGui import QImage
    junk = QImage(8, 8, QImage.Format_RGB888)
    win.ctrl.frames.frameReady.emit("click", s.videos[si].path, stale, junk)
    assert cp.canvas._img is before


def test_undo_reverts_drag_then_place(win):
    cp = _to_click(win, 50)
    s = win.ctrl.session
    i0, k0 = cp.seq[cp.idx]
    p0 = _click_canvas(cp, (600.0, 400.0))
    i1, k1 = cp.seq[cp.idx]
    assert (i1, k1) != (i0, k0)
    p1 = _click_canvas(cp, (620.0, 410.0))
    cp.go(cp.seq.index((i0, k0)))
    settle(win, cp.canvas)
    # drag the existing point by +30 widget px in x
    a = _widget_for(cp.canvas, p0)
    b = QPoint(a.x() + 30, a.y())
    QTest.mousePress(cp.canvas, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(cp.canvas, b)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, b)
    pump(5)
    assert s.videos[i0].clicks[k0] == pytest.approx(_mapped(cp.canvas, b), abs=0.011)
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)
    assert s.videos[i0].clicks[k0] == pytest.approx(p0, abs=0.011)
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)      # undoes the second placement
    assert k1 not in s.videos[i1].clicks and s.videos[i0].clicks[k0] == pytest.approx(p0, abs=0.011)
    assert cp.seq[cp.idx] == (i1, k1)


def test_stride_spinbox_sets_required_frames(win):
    cp = _to_click(win, 100)
    s = win.ctrl.session
    assert s.required_indices() == [0, 100, 200, 263]
    assert [k for i, k in cp.seq if i == 0] == [0, 100, 200, 263]
    assert len(cp.seq) == 12


# -- re-pick, confirmations, end-mode toggle -----------------------------------------

def _fill(win, cp):
    s = win.ctrl.session
    for j, (i, k) in enumerate(cp.seq):
        s.set_click(i, k, 600 + k / 10 + i, 400 + k / 20)
    win.ctrl.commit("clicks")


def test_repick_start_from_stack_asks_and_clears(win, answer):
    asked, replies = answer
    cp = _to_click(win, 100)
    _fill(win, cp)
    s = win.ctrl.session
    assert win.goto(Stage.START)
    sp = win.pages[Stage.START]
    pump(10)
    j = [r.index for r in sp.stack.rows].index(1)
    QTest.mouseClick(sp.stack, Qt.LeftButton, Qt.NoModifier, sp.stack._row_rect(j).center().toPoint())
    pump(5)
    assert sp.cur == 1 and sp.pos == STARTS[1]
    _key(sp.view, Qt.Key_Right)
    replies.append(QMessageBox.Cancel)
    _key(sp.view, Qt.Key_M)
    assert len(asked) == 1 and s.videos[1].start == STARTS[1] and len(s.videos[1].clicks) == 4
    _key(sp.view, Qt.Key_M)                            # default reply: Yes
    assert len(asked) == 2 and s.videos[1].start == STARTS[1] + 1 and s.videos[1].clicks == {}
    # video 1 now has 284 - 21 = 263 frames left, so L 264 -> 263: the others lose k=263 only
    import re
    assert re.search(r"\b6 frame labels\b", asked[1]), asked[1]   # 4 own + k=263 in videos 0 and 2
    assert s.common_length() == 263
    assert sorted(s.videos[0].clicks) == sorted(s.videos[2].clicks) == [0, 100, 200]


def test_end_mode_toggle_asks_and_prunes(win, answer):
    asked, replies = answer
    cp = _to_click(win, 100)
    _fill(win, cp)
    s = win.ctrl.session
    for i, e in enumerate((110, 140, 95)):
        s.videos[i].end = e
    assert win.goto(Stage.END)
    ep = win.pages[Stage.END]
    replies.append(QMessageBox.Cancel)
    QTest.mouseClick(ep.choice.buttons["pick"], Qt.LeftButton)
    pump(5)
    assert not s.use_end_frames and ep.choice.value() == "crop" and len(asked) == 1
    QTest.mouseClick(ep.choice.buttons["pick"], Qt.LeftButton)
    pump(5)
    assert s.use_end_frames and s.common_length() == 121     # longest breath
    assert all(sorted(v.clicks) == [0, 100] for v in s.videos)   # 200, 263 >= 121 dropped


def test_start_after_disabled_end_frame(win, answer):
    _mark_starts_with_keys(win)
    s = win.ctrl.session
    s.set_end(0, 30)                     # picked in "pick" mode earlier...
    s.set_use_end_frames(False)          # ...then switched to "crop"
    win.ctrl.commit("length")
    sp = win.pages[Stage.START]
    assert win.goto(Stage.START)
    sp.load(0)
    sp.seek(40)
    _key(sp.view, Qt.Key_M)
    assert s.videos[0].start == 40 and s.videos[0].end is None    # stale end dropped, not an error


# -- orientation, scale, results ------------------------------------------------------

def _known_clicks(win, cp, xyz_of_k):
    """Clicks projecting a known (x, y, z) path into each video; image-right = +lateral."""
    s = win.ctrl.session
    for i, k in cp.seq:
        x, y, z = xyz_of_k(k)
        t = math.radians(s.videos[i].angle_deg)
        s.set_click(i, k, 700 + x * math.cos(t) + y * math.sin(t), 500 + z)
    win.ctrl.commit("clicks")


def test_orientation_badge_scale_clicks_and_export(win, tmp_path):
    cp = _to_click(win, 100)
    _known_clicks(win, cp, lambda k: (k / 100, -k / 50, k / 25))   # interpolation is exact (linear)
    # orientation: click the LEFT badge -> image-left is +x -> exported x, y flip sign
    assert win.goto(Stage.ORIENT)
    op = win.pages[Stage.ORIENT]
    settle(win)
    left_edge = op.canvas.to_widget(QPointF(0, 0)).x()  # badge sits just inside the image's left edge
    QTest.mouseClick(op.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(int(max(left_edge + 14, 10)) + 30, op.canvas.height() // 2))
    pump(5)
    assert win.ctrl.session.x_positive == "left"
    label_orientation(win, "-x", "-y")                  # second question: same turning sense as before
    # scale: two real clicks 300 image px apart vertically, 1.5 cm
    assert win.goto(Stage.SCALE)
    sp = win.pages[Stage.SCALE]
    settle(win, sp.canvas)
    q1, q2 = _widget_for(sp.canvas, (1400, 100)), _widget_for(sp.canvas, (1400, 400))
    for q in (q1, q2):
        QTest.mouseClick(sp.canvas, Qt.LeftButton, Qt.NoModifier, q)
        pump(5)
    sp.unit.setCurrentText("cm")
    sp.dist.setFocus()
    sp.dist.selectAll()
    QTest.keyClicks(sp.dist, "1.5")
    pump(5)
    e1, e2 = _mapped(sp.canvas, q1), _mapped(sp.canvas, q2)
    mmpp = 15.0 / math.dist(e1, e2)
    sc = win.ctrl.session.scale
    assert sc.mm == pytest.approx(15.0) and sc.mm_per_px == pytest.approx(mmpp, rel=1e-4)
    # results: table == CSV == the session fit, and the same fit with mu = 0 (explicit: plain least squares;
    # the default mu would pull x/y toward each plane) == hand values, all at the original 2e-4
    win.ctrl.session.smoothing = 0.0
    assert win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    out = rp.export_to(str(tmp_path / "o.csv"))
    rows = list(csv.DictReader(open(out[0])))
    L = win.ctrl.session.common_length()
    assert len(rows) == L
    model = rp.table.model() if hasattr(rp, "table") else None
    assert [float(rows[L - 1][c]) for c in ("x_px", "y_px", "z_px", "x_mm")] == [0, 0, 0, 0]   # closed loop
    from pigmotion.fusion import fuse_session
    fit, ls = fuse_session(win.ctrl.session), fuse_session(win.ctrl.session, mu=0.0)
    for k in (0, 1, 100, 150, L - 2):                         # no smoothing: only the pinned last frame moves
        want = np.array([-(k / 100), -(-k / 50), k / 25])   # x_sign = -1 flips x and y
        got = np.array([float(rows[k][c]) for c in ("x_px", "y_px", "z_px")])
        np.testing.assert_allclose(got, fit.xyz_px[k], atol=2e-4)
        np.testing.assert_allclose([float(rows[k][c]) for c in ("x_mm", "y_mm", "z_mm")], fit.xyz_mm[k], atol=2e-4)
        np.testing.assert_allclose(ls.xyz_px[k], want, atol=2e-4)
        np.testing.assert_allclose(ls.xyz_mm[k], want * mmpp, atol=2e-4)
        if model is not None:
            vals = [model.value(k, c) for c in range(9)]
            np.testing.assert_allclose(vals, [float(rows[k][c]) for c in rows[k]], atol=2e-4)


def test_live_panel_matches_results_when_complete(win):
    cp = _to_click(win, 100)
    win.ctrl.session.x_positive = "left"
    win.ctrl.session.flip_y = True
    win.ctrl.commit("orient")
    _known_clicks(win, cp, lambda k: (math.sin(k / 30) * 5, k / 40, -k / 60))
    cp._recompute()
    wait_until(cp.fusion_idle, 5, "live fusion")
    live = cp.result
    assert win.goto(Stage.EXPORT)
    res = win.pages[Stage.EXPORT].result
    np.testing.assert_allclose(live.xyz_px, res.xyz_px, equal_nan=True)


def test_reopen_restores_picks_on_canvas(win, tmp_path):
    cp = _to_click(win, 100)
    s = win.ctrl.session
    s.set_click(0, 0, 611.25, 422.5)
    s.set_click(0, 100, 612.0, 430.0)
    win.ctrl.commit("clicks")
    assert win.goto(Stage.CLICK)
    path = win.ctrl.path
    win.ctrl.new_session()
    settle(win)
    assert win.open_session(path)
    wait_until(lambda: win.current_page().stage == Stage.CLICK, 20, "resume")
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    assert cp.seq[cp.idx] == (0, 200)                  # first missing required pick
    cp.go(cp.seq.index((0, 100)))
    assert (cp.canvas.point.x(), cp.canvas.point.y()) == (612.0, 430.0)
    assert (cp.canvas.ghost.x(), cp.canvas.ghost.y()) == (611.25, 422.5)
    cp.go(cp.seq.index((0, 200)))
    assert (cp.canvas.ghost.x(), cp.canvas.ghost.y()) == (612.0, 430.0)   # previous click, not first
    assert win.ctrl.session.stride == 100 and win.ctrl.session.videos[2].angle_deg == 45.0


# -- device pixel ratio 2 (separate process: the scale factor is fixed per QApplication) --

def test_click_mapping_at_dpr2(tmp_path):
    script = textwrap.dedent("""
        import os, sys
        os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["QT_SCALE_FACTOR"] = "2"
        from PySide6.QtCore import QPoint, QSize, Qt
        from PySide6.QtGui import QImage
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QSettings, QStandardPaths
        QStandardPaths.setTestModeEnabled(True)
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, sys.argv[1])
        from pigmotion.gui.app import create_app
        app = create_app([], org="pigmotion-tests-dpr")
        from pigmotion.gui.pages.click_page import ClickCanvas
        c = ClickCanvas(); c.resize(800, 600); c.show(); app.processEvents()
        assert c.devicePixelRatioF() == 2.0, c.devicePixelRatioF()
        import numpy as np
        yy, xx = np.mgrid[0:1080, 0:1440]
        a = np.empty((1080, 1440, 3), np.uint8)
        a[..., 0], a[..., 1] = xx & 255, yy & 255
        a[..., 2] = ((xx >> 8) & 15) | (((yy >> 8) & 15) << 4)
        a = np.ascontiguousarray(a)
        c.set_image(QImage(a.data, 1440, 1080, 3 * 1440, QImage.Format_RGB888).copy())
        for _ in range(4):
            c.zoom_by(1.4)
        app.processEvents()
        q = QPoint(413, 287)
        g = c.grab().toImage()
        assert g.devicePixelRatio() == 2.0
        col = g.pixelColor(int(q.x() * 2), int(q.y() * 2))
        dx, dy = col.red() + 256 * (col.blue() & 15), col.green() + 256 * (col.blue() >> 4)
        got = []
        c.placed.connect(lambda p: got.append((p.x(), p.y())))
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
        tol = 0.51 + 1 / c.scale()
        assert got and abs(got[0][0] - dx - 0.5) <= tol and abs(got[0][1] - dy - 0.5) <= tol, (got, dx, dy)
        print("OK")
    """)
    r = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=60,
                       cwd=Path(__file__).resolve().parents[1])
    assert "OK" in r.stdout, r.stderr[-2000:]


# -- add / remove videos keep geometry -----------------------------------------------

def test_add_unnumbered_video_keeps_filename_angles(tmp_path):
    s = Session.from_paths([tmp_path / "000_a.mp4", tmp_path / "030_a.mp4", tmp_path / "100_a.mp4"])
    s.add_videos([tmp_path / "notes.mp4"])
    assert [v.angle_deg for v in s.videos[:3]] == [0, 30, 100]
    assert s.videos[3].name == "notes.mp4" and s.videos[3].angle_deg == 100 + s.spacing_deg


def test_add_video_keeps_scale_video(tmp_path):
    s = Session.from_paths([tmp_path / "a.mp4", tmp_path / "c.mp4"])
    s.scale.video_index = 1                                   # c.mp4
    s.add_videos([tmp_path / "b.mp4"])
    assert s.videos[s.scale.video_index].name == "c.mp4"


def test_remove_video_keeps_angles_of_clicked_videos(tmp_path):
    s = Session.from_paths([tmp_path / n for n in ("a.mp4", "b.mp4", "c.mp4")], spacing_deg=20)
    s.videos[2].clicks = {0: (1.0, 1.0)}
    s.remove_video(1)
    assert s.videos[1].angle_deg == 40.0                      # c.mp4 was acquired at 40 deg
