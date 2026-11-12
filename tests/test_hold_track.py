"""Hold-to-track on the Click page, driven by real QTest press/move/release on the canvas.

Setup: videos 000/020/040 with starts 14, 31, 6 -> L = min(273, 253, 283) = 253; stride 100 ->
required k = 0, 100, 200, 252 per video. Hold rate 5 fps -> each frame is shown 200 ms and the cursor is
sampled at the end of that dwell, so moving the mouse right after a frame appears decides its pick.
"""
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from pigmotion.gui.walkthrough import mark_starts, pump, settle, wait_until
from pigmotion.session import Session, Stage

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
pytestmark = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")
REQ = [0, 100, 200, 252]


def _to_click(win, tmp_path, rate=5):
    win.ctrl.new_session(VIDEOS[:3], spacing_deg=60.0, path=tmp_path / "h.session.json")
    settle(win)
    s = win.ctrl.session
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    s.set_stride(100)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    cp.rate.setValue(rate)
    settle(win, cp.canvas)
    assert s.common_length() == 253 and s.required_indices() == REQ
    return s, cp


def _pattern(w, h):
    """Image whose colour encodes its own pixel: x = R + 256*(B&15), y = G + 256*(B>>4)."""
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.empty((h, w, 3), np.uint8)
    a[..., 0], a[..., 1] = xx & 255, yy & 255
    a[..., 2] = ((xx >> 8) & 15) | (((yy >> 8) & 15) << 4)
    a = np.ascontiguousarray(a)
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def _expected(cp, pts):
    """Image coords for widget points, cross-checked against the pixel actually painted there."""
    c = cp.canvas
    size = c.image_size()
    c.set_image(_pattern(size.width(), size.height()))
    c.repaint()
    img = c.grab().toImage()
    dpr = img.devicePixelRatio()
    out = []
    for q in pts:
        col = img.pixelColor(int(q.x() * dpr), int(q.y() * dpr))
        drawn = (col.red() + 256 * (col.blue() & 15) + 0.5, col.green() + 256 * (col.blue() >> 4) + 0.5)
        m = c.to_image(QPointF(q))
        e = (round(m.x(), 2), round(m.y(), 2))
        assert abs(e[0] - drawn[0]) <= 3 and abs(e[1] - drawn[1]) <= 3, (e, drawn)   # fit: downscaled
        out.append(e)
    cp.show_current()                                # back to the real frame
    return out


def _pts(cp):
    c = cp.canvas
    cx, cy = c.width() // 2, (c.height() + c.STRIP) // 2
    return [QPoint(cx - 60, cy - 30), QPoint(cx + 10, cy + 5), QPoint(cx + 70, cy + 40), QPoint(cx - 20, cy + 60)]


def _start_hold(cp, q):
    QTest.mousePress(cp.canvas, Qt.LeftButton, Qt.NoModifier, q)
    wait_until(lambda: cp.run is not None, 3, "hold-run to start")


def _wait_recorded(cp, n):
    wait_until(lambda: len(cp.run["before"]) >= n, 5, f"{n} frames recorded")
    assert len(cp.run["before"]) == n


def test_quick_click_unchanged(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    q = _pts(cp)[0]
    (e,) = _expected(cp, [q])
    QTest.mouseClick(cp.canvas, Qt.LeftButton, Qt.NoModifier, q)
    pump(400)                                        # longer than HOLD_MS: nothing more may happen
    assert cp.run is None and s.videos[0].clicks == {0: e} and cp.seq[cp.idx] == (0, 100)
    assert cp.undo_stack == [(0, 0, None, e)]


def test_hold_records_press_and_following_frames(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    q0, q1, q2, _ = _pts(cp)
    e0, e1, e2 = _expected(cp, [q0, q1, q2])
    _start_hold(cp, q0)
    t_shown = time.monotonic()                       # k=100 is on screen from here
    assert cp.canvas.tracking == "● tracking 5 fps"
    assert s.videos[0].clicks == {0: e0} and cp.seq[cp.idx] == (0, 100)   # press = pick of frame k=0
    pump(100)                                        # halfway through the 200 ms dwell of k=100 ...
    assert len(cp.run["before"]) == 1                # ... nothing sampled yet
    QTest.mouseMove(cp.canvas, q1)                   # the cursor settles late in the dwell
    _wait_recorded(cp, 2)
    assert time.monotonic() - t_shown >= 0.18        # sampled at the END of the dwell, not before
    assert s.videos[0].clicks[100] == e1 and cp.seq[cp.idx] == (0, 200)   # stride honoured: 100 -> 200
    QTest.mouseMove(cp.canvas, q2)
    _wait_recorded(cp, 3)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q2)
    pump(10)
    assert cp.run is None and cp.canvas.tracking == ""
    assert s.videos[0].clicks == {0: e0, 100: e1, 200: e2}
    assert cp.seq[cp.idx] == (0, 252)                # next unrecorded frame
    assert all(v.clicks == {} for v in s.videos[1:])
    assert Session.load(win.ctrl.path).videos[0].clicks == {0: e0, 100: e1, 200: e2}   # saved at release
    assert cp.undo_stack == [("hold", 0, {0: None, 100: None, 200: None}, 0)]


def test_hold_overwrites_and_single_undo_restores(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    s.set_click(0, 0, 1.0, 1.0)
    s.set_click(0, 100, 2.0, 2.0)
    win.ctrl.commit("clicks")
    cp.go(0)
    q0, q1, q2, _ = _pts(cp)
    e0, e1, e2 = _expected(cp, [q0, q1, q2])
    _start_hold(cp, q0)
    QTest.mouseMove(cp.canvas, q1)
    _wait_recorded(cp, 2)
    QTest.mouseMove(cp.canvas, q2)
    _wait_recorded(cp, 3)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q2)
    assert s.videos[0].clicks == {0: e0, 100: e1, 200: e2}          # existing picks overwritten
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)                     # ONE step undoes the whole hold
    assert s.videos[0].clicks == {0: (1.0, 1.0), 100: (2.0, 2.0)}
    assert cp.seq[cp.idx] == (0, 0)                                  # back where the hold began
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)                     # nothing older: no change
    assert s.videos[0].clicks == {0: (1.0, 1.0), 100: (2.0, 2.0)}


def test_hold_stops_at_last_frame_of_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    cp.go(cp.seq.index((0, 200)))
    settle(win, cp.canvas)
    q0, q1, _, _ = _pts(cp)
    e0, e1 = _expected(cp, [q0, q1])
    msgs = []
    win.ctrl.message.connect(msgs.append)
    _start_hold(cp, q0)
    QTest.mouseMove(cp.canvas, q1)
    wait_until(lambda: cp.run["done"], 5, "run to reach the last frame")
    pump(700)                                        # keep holding for 3+ more dwells
    assert s.videos[0].clicks == {200: e0, 252: e1}
    assert s.videos[1].clicks == {} and cp.seq[cp.idx] == (0, 252)  # never rolled into video 1
    assert msgs[-1] == "Hold reached the last frame of this video; release the mouse"
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q1)
    assert cp.seq[cp.idx] == (0, 0) and s.videos[1].clicks == {}     # release moves on like a click: k=0, 100 still missing


def test_press_on_existing_point_drags_not_tracks(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    s.set_click(0, 0, 700.0, 500.0)
    win.ctrl.commit("clicks")
    cp.go(0)
    c = cp.canvas
    a = c.to_widget(QPointF(700.0, 500.0)).toPoint()
    b = QPoint(a.x() + 30, a.y() + 10)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, a)
    pump(500)                                        # well past HOLD_MS
    assert cp.run is None
    QTest.mouseMove(c, b)
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, b)
    m = c.to_image(QPointF(b))
    assert s.videos[0].clicks == {0: (round(m.x(), 2), round(m.y(), 2))} and cp.seq[cp.idx] == (0, 0)


def test_leaving_image_pauses_and_resumes(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    q0, q1, _, _ = _pts(cp)
    e0, e1 = _expected(cp, [q0, q1])
    _start_hold(cp, q0)
    QTest.mouseMove(cp.canvas, QPoint(q0.x(), 5))    # onto the caption strip: off the image
    pump(700)                                        # 3+ dwells
    assert len(cp.run["before"]) == 1 and cp.seq[cp.idx] == (0, 100)   # nothing recorded, no advance
    QTest.mouseMove(cp.canvas, q1)
    _wait_recorded(cp, 2)
    assert s.videos[0].clicks == {0: e0, 100: e1}
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q1)


def test_escape_cancels_and_reverts(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    s.set_click(0, 100, 2.0, 2.0)
    win.ctrl.commit("clicks")
    cp.go(0)
    q0, q1, _, _ = _pts(cp)
    _start_hold(cp, q0)
    QTest.mouseMove(cp.canvas, q1)
    _wait_recorded(cp, 2)
    QTest.keyClick(cp.canvas, Qt.Key_Escape)
    assert cp.run is None and s.videos[0].clicks == {100: (2.0, 2.0)} and cp.seq[cp.idx] == (0, 0)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q1)  # the later release does nothing
    pump(300)
    assert s.videos[0].clicks == {100: (2.0, 2.0)} and cp.undo_stack == []
    assert Session.load(win.ctrl.path).videos[0].clicks == {100: (2.0, 2.0)}


def test_run_waits_for_the_frame_to_be_displayed(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    q0, q1, _, _ = _pts(cp)
    _start_hold(cp, q0)
    cp._shown_key = None                             # as if k=100's picture had not arrived yet
    QTest.mouseMove(cp.canvas, q1)
    pump(700)
    assert len(cp.run["before"]) == 1 and cp.seq[cp.idx] == (0, 100)
    cp.show_current()                                # picture arrives
    _wait_recorded(cp, 2)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q1)


def test_rate_is_set_by_keys_persisted_and_used(win, tmp_path, app):
    s, cp = _to_click(win, tmp_path)
    r = cp.rate
    r.setFocus()
    r.selectAll()
    QTest.keyClicks(r, "12")
    QTest.keyClick(r, Qt.Key_Return)
    pump(5)
    from PySide6.QtWidgets import QApplication
    assert r.value() == 12 and QApplication.focusWidget() is cp.canvas
    assert int(QSettings().value("hold_rate")) == 12
    from pigmotion.gui.mainwindow import MainWindow
    w2 = MainWindow()
    try:
        assert w2.pages[Stage.CLICK].rate.value() == 12
    finally:
        w2.close()
        w2.deleteLater()
    q0 = _pts(cp)[0]
    _start_hold(cp, q0)
    assert cp.canvas.tracking == "● tracking 12 fps" and cp._dwell.interval() == 1000 // 12
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, q0)
    r.setValue(5)
