"""Click page advance: stay on the current video (probe position) until all its required frames are done.

Setup as test_hold_track: videos 000/020/040, starts 14/31/6 -> L = 253; stride 100 -> required k = 0, 100,
200, 252. Inputs are real QTest clicks/keys/presses on the widgets.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from pigmotion.gui.walkthrough import mark_starts, pump, settle, wait_until
from pigmotion.session import Session, Stage, VideoEntry

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
needs_videos = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")
REQ = [0, 100, 200, 252]


def _to_click(win, tmp_path, n=3):
    win.ctrl.new_session(VIDEOS[:n], spacing_deg=60.0 if n == 3 else 20.0, path=tmp_path / "a.session.json")
    settle(win)
    s = win.ctrl.session
    win.goto(Stage.START)
    mark_starts(win, list(range(n)))
    s.set_stride(100)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    cp.rate.setValue(5)
    settle(win, cp.canvas)
    return s, cp


def _fill(s, i, ks):
    for k in ks:
        s.set_click(i, k, 600.0, 400.0)


def _at(cp, i, k):
    cp.go(cp.seq.index((i, k)))


def _click(cp):
    c = cp.canvas
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, QPoint(c.width() // 2, (c.height() + c.STRIP) // 2))
    pump(5)


def test_next_missing_pick_prefers_current_video():
    s = Session(videos=[VideoEntry(path=f"/v{i}.mp4", angle_deg=20.0 * i, start=0, frame_count=10)
                        for i in range(3)], stride=3)
    assert s.required_indices() == [0, 3, 6, 9]
    for k in (3, 9):
        s.set_click(1, k, 0, 0)
    assert s.next_missing_pick(1, after=3) == (1, 6)
    assert s.next_missing_pick(1, after=6) == (1, 0)           # wraps inside video 1 before leaving it
    for k in (0, 6):
        s.set_click(1, k, 0, 0)
    assert s.next_missing_pick(1, after=9) == (2, 0)           # then the following videos, wrapping
    for k in s.required_indices():
        s.set_click(2, k, 0, 0)
    assert s.next_missing_pick(1) == (0, 0)
    for k in s.required_indices():
        s.set_click(0, k, 0, 0)
    assert s.next_missing_pick(1) is None


@needs_videos
def test_click_on_last_frame_wraps_within_unfinished_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _at(cp, 0, 252)
    _click(cp)
    assert 252 in s.videos[0].clicks and cp.seq[cp.idx] == (0, 0)   # not (1, 0): video 0 still has gaps


@needs_videos
def test_click_skips_already_clicked_frames_of_current_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, [100])
    _fill(s, 1, [0])
    _at(cp, 0, 0)
    _click(cp)
    assert cp.seq[cp.idx] == (0, 200)


@needs_videos
def test_finishing_a_video_moves_to_next_video_with_missing_clicks(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, [0, 100, 252])
    _fill(s, 1, REQ)                                 # complete: skipped
    _fill(s, 2, [0])
    _at(cp, 0, 200)
    _click(cp)
    assert s.is_video_complete(0) and cp.seq[cp.idx] == (2, 100)


@needs_videos
def test_repick_in_finished_video_stays_in_that_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, REQ)
    _at(cp, 0, 100)
    _click(cp)
    assert cp.seq[cp.idx] == (0, 200)
    _at(cp, 0, 252)
    _click(cp)
    assert cp.seq[cp.idx] == (0, 252)                # last frame: stays, no jump to video 1


@needs_videos
def test_last_missing_click_overall_stays_and_says_so(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    for i in range(3):
        _fill(s, i, REQ)
    s.remove_click(1, 100)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    _at(cp, 1, 100)
    _click(cp)
    assert cp.seq[cp.idx] == (1, 100) and msgs[-1].startswith("All required frames labelled")


@needs_videos
def test_N_prefers_current_video_then_others(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, [100, 200, 252])
    _at(cp, 0, 252)
    QTest.keyClick(cp.canvas, Qt.Key_N)
    assert cp.seq[cp.idx] == (0, 0)                  # not (1, 0)
    _fill(s, 0, [0])
    QTest.keyClick(cp.canvas, Qt.Key_N)
    assert cp.seq[cp.idx] == (1, 0)


@needs_videos
def test_enter_resumes_in_current_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, [0])
    _fill(s, 2, [0, 100])
    _at(cp, 2, 0)
    win.goto(Stage.START)
    assert win.goto(Stage.CLICK)
    assert cp.seq[cp.idx] == (2, 200)                # not video 0's gap


def _cell_center(table, row, col):
    return table.visualItemRect(table.item(row, col)).center()


@needs_videos
def test_table_cell_and_header_switch_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 2, [0])
    t = cp.table
    QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.NoModifier, _cell_center(t, 1, 2))
    assert cp.seq[cp.idx] == (2, 100)
    assert [ix.column() for ix in t.selectionModel().selectedIndexes()] == [2] * 3
    hh = t.horizontalHeader()
    QTest.mouseClick(hh.viewport(), Qt.LeftButton, Qt.NoModifier,
                     QPoint(hh.sectionViewportPosition(1) + hh.sectionSize(1) // 2, hh.height() // 2))
    assert cp.seq[cp.idx] == (1, 0)
    assert {ix.column() for ix in t.selectionModel().selectedIndexes()} == {1}


@needs_videos
@pytest.mark.skipif(len(VIDEOS) < 9, reason="needs all 9 example videos")
def test_table_scrolls_to_current_video(win, tmp_path):
    s, cp = _to_click(win, tmp_path, n=9)
    t = cp.table
    t.horizontalHeader().setSectionResizeMode(t.horizontalHeader().ResizeMode.Fixed)
    t.setFixedWidth(200)                             # force a horizontal scroll bar
    pump(20)
    req = s.required_indices()
    for i in (8, 0, 5):
        _fill(s, (i - 1) % 9, req[:-1])              # finishing video i-1 by a click moves to video i
        _at(cp, (i - 1) % 9, req[-1])
        _click(cp)
        pump(20)
        assert cp.seq[cp.idx][0] == i
        r = t.visualItemRect(t.item(0, i))
        assert r.left() >= 0 and r.right() <= t.viewport().width(), (i, r)
        for j in range(9):
            s.clear_clicks(j)


@needs_videos
def test_hold_release_after_finishing_video_moves_on_without_stray_click(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _fill(s, 0, [0, 100])
    _at(cp, 0, 200)
    c = cp.canvas
    q = QPoint(c.width() // 2, (c.height() + c.STRIP) // 2)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, q)
    wait_until(lambda: cp.run is not None, 3, "hold-run to start")
    QTest.mouseMove(c, q + QPoint(5, 5))
    wait_until(lambda: cp.run["done"], 5, "run to reach the last frame")
    pump(500)
    assert cp.seq[cp.idx] == (0, 252)                # mid-gesture: still on video 0
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, q + QPoint(5, 5))
    pump(400)
    assert s.is_video_complete(0) and cp.seq[cp.idx] == (1, 0) and s.videos[1].clicks == {}


@needs_videos
def test_hold_release_on_unfinished_video_stays_in_it(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    _at(cp, 0, 200)
    c = cp.canvas
    q = QPoint(c.width() // 2, (c.height() + c.STRIP) // 2)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, q)
    wait_until(lambda: cp.run is not None, 3, "hold-run to start")
    QTest.mouseMove(c, q + QPoint(5, 5))
    wait_until(lambda: cp.run["done"], 5, "run to reach the last frame")
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, q + QPoint(5, 5))
    pump(400)
    assert cp.seq[cp.idx] == (0, 0) and s.videos[1].clicks == {}
