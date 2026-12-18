"""Third review pass: tests that fail if a fix-round fix is reverted where the existing
regression tests do not, plus repros of bugs introduced by the fix round.

Uses tests/conftest.py (`app`, `win`, `answers`). Real QTest input wherever the behaviour is
about input; expected values are hand-derived from the frames/pixels chosen here.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from pigmotion.gui.walkthrough import label_orientation, mark_starts, pump, settle, wait_until
from pigmotion.session import Stage

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
pytestmark = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")


def _session(win, tmp_path, n=3, spacing=60.0):
    win.ctrl.new_session(VIDEOS[:n], spacing_deg=spacing, path=tmp_path / "t.session.json")
    settle(win)
    return win.ctrl.session


def _to_click(win, tmp_path, stride=100, n=3):
    s = _session(win, tmp_path, n)
    win.goto(Stage.START)
    mark_starts(win, list(range(n)))                 # starts 14, 31, 6 -> L = min(273, 253, 283) = 253
    s.set_stride(stride)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    return s, cp


def _click(cp, x, y):
    w = cp.canvas.to_widget(QPointF(x, y)).toPoint()
    QTest.mouseClick(cp.canvas, Qt.LeftButton, Qt.NoModifier, w)
    pump(5)


def _key(widget, key, repeat=False, mods=Qt.NoModifier, text=""):
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, key, mods, text, repeat))
    pump(5)


# -- B3: the hook itself (reverting it is otherwise invisible: ERRORS just stays empty) ------------

def test_B3_hook_records_exceptions_from_slots(app):
    from pigmotion.gui import app as appmod
    appmod.ERRORS.clear()
    b = QPushButton("x")

    def boom():
        raise RuntimeError("from slot")
    b.clicked.connect(boom)
    QTest.mouseClick(b, Qt.LeftButton)
    QTimer.singleShot(0, boom)
    pump(20)
    assert appmod.ERRORS == ["RuntimeError: from slot"] * 2
    appmod.ERRORS.clear()


# -- B1: stale undo entry must not touch the video that slid into its index --------------------

def test_B1_undo_after_remove_does_not_hit_shifted_video(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)
    cp.go(cp.seq.index((2, 100)))
    _click(cp, 620.0, 410.0)                         # video 2 (040), k=100
    cp.go(cp.seq.index((1, 100)))
    _click(cp, 600.0, 400.0)                         # video 1 (020), k=100: top of the undo stack
    kept = s.videos[2].clicks[100]
    win.goto(Stage.IMPORT)
    imp = win.pages[Stage.IMPORT]
    imp.table.selectRow(0)                           # remove 000 (no clicks -> no confirm)
    imp._remove_selected()
    settle(win)
    assert [v.name for v in s.videos] == ["020_cropped.mp4", "040_cropped.mp4"]
    win.goto(Stage.CLICK)
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)     # stale (1, 100, None) would delete 040's click
    assert s.videos[1].clicks.get(100) == kept and 100 in s.videos[0].clicks


# -- B2: the other two no-repeat keys on the click page ----------------------------------------

def test_B2_held_delete_and_next_do_not_repeat(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    for x in (600.0, 601.0, 602.0):                  # k = 0, 100, 200 of video 0
        _click(cp, x, 400.0)
    cp.go(cp.seq.index((0, 100)))
    for rep in (False, True, True):
        _key(cp.canvas, Qt.Key_Delete, rep)
    assert sorted(s.videos[0].clicks) == [0, 200]    # one delete, not three
    cp.go(0)
    for rep in (False, True, True):
        _key(cp.canvas, Qt.Key_N, rep, text="n")
    assert cp.seq[cp.idx] == (0, 100)                # first unclicked after k=0, once


# -- B10: mark during real playback records the picture on screen -----------------------------

def test_B10_mark_while_playing_via_keys(win, tmp_path):
    s = _session(win, tmp_path)
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(100)
    settle(win, sp.view)
    _key(sp.view, Qt.Key_Space, text=" ")
    wait_until(lambda: sp.pos >= 104 and sp._awaiting is not None, 15, "playback waiting on a decode")
    shown = sp.shown
    assert shown is not None and shown < sp.pos      # the picture lags the playhead
    _key(sp.view, Qt.Key_M, text="m")
    assert s.videos[0].start == shown and not sp.playing


# -- B13: the export *button* must ask, and Cancel must not write -------------------------------

def test_B13_export_button_asks_and_cancel_writes_nothing(win, tmp_path, answers, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    s, cp = _to_click(win, tmp_path)
    for k in s.required_indices():                   # only video 0 complete
        s.set_click(0, k, 600.0 + k / 10, 400.0)
    win.ctrl.commit("clicks")
    label_orientation(win)
    win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (asked.append(1), (str(tmp_path / "o.csv"), ""))[1]))
    answers.queue.append(False)
    QTest.mouseClick(rp.export_btn, Qt.LeftButton)
    assert len(answers.log) == 1 and "Only 1 of 3 videos" in answers.log[0][1]
    assert asked == [] and not (tmp_path / "o.csv").exists()
    answers.queue.append(True)
    QTest.mouseClick(rp.export_btn, Qt.LeftButton)
    assert asked == [1] and (tmp_path / "o.csv").exists()


# -- D13: undo restores what the mark discarded --------------------------------------------------

def test_D13_undo_start_mark_restores_discarded_clicks(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)
    _click(cp, 600.0, 400.0)                         # video 0, k=0
    before = dict(s.videos[0].clicks)
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    _key(sp.view, Qt.Key_Right)                      # 14 -> 15
    answers.queue.append(True)
    _key(sp.view, Qt.Key_M, text="m")
    assert s.videos[0].start == 15 and s.videos[0].clicks == {}
    win.undo_act.trigger()
    assert s.videos[0].start == 14 and s.videos[0].clicks == before


# -- regressions introduced by D13 (snapshot undo restores *every* video's state) ----------------

def test_start_undo_keeps_clicks_placed_later(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)                 # last mark on the stack: start of video 2
    for x in (600.0, 601.0, 602.0, 603.0, 604.0):     # video 0: k = 0, 100, 200, 252; video 1: k = 0
        _click(cp, x, 400.0)
    assert len(s.videos[0].clicks) == 4 and len(s.videos[1].clicks) == 1
    win.goto(Stage.START)
    win.undo_act.trigger()                           # undo "start of 040 = 6"
    assert s.videos[2].start is None
    assert len(s.videos[0].clicks) == 4 and len(s.videos[1].clicks) == 1


def test_end_undo_keeps_later_start_change(win, tmp_path, answers):
    s = _session(win, tmp_path, n=2, spacing=90.0)
    win.goto(Stage.START)
    mark_starts(win, [0, 1])                         # 14, 31
    win.goto(Stage.END)
    ep = win.pages[Stage.END]
    ep._choice_changed("pick")
    ep.load(0)
    ep.seek(120)
    settle(win, ep.view)
    _key(ep.view, Qt.Key_M, text="m")
    assert s.videos[0].end == 120
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(1)
    sp.seek(50)
    settle(win, sp.view)
    _key(sp.view, Qt.Key_M, text="m")
    assert s.videos[1].start == 50
    win.goto(Stage.END)
    win.undo_act.trigger()                           # undo the end mark of video 0 only
    assert s.videos[0].end is None and s.videos[1].start == 50


# -- C8: wait for the (30 ms, debounced) live fusion before reading the table ----------------------

def test_C8_depth_rms_dash_for_one_view_number_for_two(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    req = s.required_indices()
    for k in req:                                    # video 0 complete, depth moves 0..2 px
        s.set_click(0, k, 600.0, 400.0 + k / 126)
    win.ctrl.commit("clicks")
    wait_until(lambda: cp.result is not None and int(cp.result.used.sum()) == 1, 5, "live fusion")
    # one view: a number, not "—"; the depth ends 2 px off frame 0, which the closed loop pins back to 0,
    # so the residual is that closure mismatch spread over the frames near the seam
    from pigmotion.fusion import fuse_session
    ref = fuse_session(s, include_incomplete=True)
    assert cp.table_values()[0][2] == f"{ref.depth_rms_px[0]:.2f}"
    opened = fuse_session(s, include_incomplete=True, closed=False)
    assert opened.depth_rms_px[0] < 0.01 < ref.depth_rms_px[0]      # all of it is the seam: open fit is exact
    for k in req:                                    # video 1 complete, depth constant -> deviations ±w/2
        s.set_click(1, k, 610.0, 400.0)
    win.ctrl.commit("clicks")
    wait_until(lambda: int(cp.result.used.sum()) == 2, 5, "live fusion")
    assert cp.table_values()[0][2] not in ("—", "")
    # the symmetric ±w/2 split (equal in the open fit) plus video 0's own seam mismatch in the closed fit
    ref = fuse_session(s, include_incomplete=True)
    assert [cp.table_values()[i][2] for i in (0, 1)] == [f"{ref.depth_rms_px[i]:.2f}" for i in (0, 1)]
    opened = fuse_session(s, include_incomplete=True, closed=False)
    assert opened.depth_rms_px[0] == pytest.approx(opened.depth_rms_px[1], abs=0.011)


# -- B8: the one malformed shape the explicit validators do not cover ----------------------------

def test_B8_from_dict_missing_videos_key_is_valueerror():
    from pigmotion.session import Session
    with pytest.raises(ValueError):
        Session.from_dict({"version": 1})
