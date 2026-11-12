"""Click page: "not visible" marks (X), the second pass, no-data frames, hold-to-track over hidden marks.

Setup as tests/test_hold_track.py: videos 000/020/040, starts 14, 31, 6 -> L = 253; stride 100 ->
grid k = 0, 100, 200, 252.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from pigmotion.gui.walkthrough import mark_ends, mark_starts, pump, settle, wait_until
from pigmotion.session import HIDDEN, NO_DATA, Stage

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
pytestmark = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")


def _to_click(win, tmp_path, stride=100):
    win.ctrl.new_session(VIDEOS[:3], spacing_deg=60.0, path=tmp_path / "h.session.json")
    settle(win)
    s = win.ctrl.session
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    s.set_stride(stride)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    return s, cp


def _click(cp, dx=0):
    c = cp.canvas
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, QPoint(c.width() // 2 + dx, (c.height() + c.STRIP) // 2))
    pump(5)


def _key(win, key):
    QTest.keyClick(win.pages[Stage.CLICK].canvas, key)
    pump(5)


def test_x_marks_hidden_and_advances_like_a_click(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    assert cp.seq[cp.idx] == (0, 0)
    assert not cp.hide_btn.isEnabled() and "Frame 0 is always visible" in cp.hide_btn.toolTip()
    msgs = []
    win.ctrl.message.connect(msgs.append)
    _key(win, Qt.Key_X)                                   # k = 0: refused, explained
    assert s.videos[0].hidden == set() and cp.seq[cp.idx] == (0, 0) and "always visible" in msgs[-1]
    _click(cp)                                            # k=0 clicked -> k=100
    assert cp.seq[cp.idx] == (0, 100) and cp.hide_btn.isEnabled()
    _key(win, Qt.Key_X)
    assert s.videos[0].hidden == {100} and cp.seq[cp.idx] == (0, 200)      # advanced like a click
    cp.go(cp.seq.index((0, 100)))
    assert cp.canvas.hidden and cp.canvas.point is None and not cp.hide_btn.isEnabled()
    assert cp.del_btn.isEnabled() and 100 in cp.track.hidden
    img = cp.canvas.grab()                                 # the badge paints without error
    assert not img.isNull()
    cp.undo()                                             # undo the X
    assert s.videos[0].hidden == set() and cp.seq[cp.idx] == (0, 100)
    cp.hide_btn.click()                                    # the button does the same
    assert s.get_mark(0, 100) == HIDDEN
    cp.go(cp.seq.index((0, 100)))
    _click(cp, 15)                                         # a click replaces the mark
    assert 100 in s.videos[0].clicks and s.videos[0].hidden == set()
    cp.undo()
    assert s.get_mark(0, 100) == HIDDEN                    # ... and undo brings the mark back
    cp.go(cp.seq.index((0, 100)))
    _key(win, Qt.Key_Delete)                               # delete removes the mark
    assert s.get_mark(0, 100) is None and not cp.canvas.hidden
    cp.undo()
    assert s.get_mark(0, 100) == HIDDEN


def test_second_pass_after_grid_with_status_text(win, tmp_path):
    s, cp = _to_click(win, tmp_path, stride=40)          # grid 0, 40, 80, ..., 240, 252
    assert cp.pass_text(0) == ""
    _click(cp)                                            # 0
    _click(cp)                                            # 40
    assert cp.pass_text(0).startswith("First pass")
    _key(win, Qt.Key_X)                                   # 80 hidden: 41..79 become required but come later
    assert cp.seq[cp.idx] == (0, 120) and s.required_indices(0)[:4] == [0, 40, 41, 42]
    for _ in range(4):                                    # 120 .. 240 hidden, then 252
        _key(win, Qt.Key_X)
    assert cp.seq[cp.idx] == (0, 252)
    _key(win, Qt.Key_X)
    assert cp.seq[cp.idx] == (0, 41)                      # second pass: the transition frames, same video
    assert cp.pass_text(0) == ("Second pass: 39 frames around visibility changes — label each as clicked or "
                               "not visible.")
    assert cp.pass_lbl.isVisible() and cp.pass_lbl.text() == cp.pass_text(0)
    for _ in range(20):
        _click(cp)                                        # 41..60 visible
    assert cp.seq[cp.idx] == (0, 61)
    for _ in range(19):
        _key(win, Qt.Key_X)                               # 61..79 hidden
    assert s.is_video_complete(0) and cp.seq[cp.idx][0] == 1                 # then the next video
    assert cp.table_values()[0][0] == "✓" and cp.table_values()[1][0] != "✓"
    done, total = s.click_progress()
    assert total == len(s.required_indices(0)) + 2 * len(s.grid_indices(1)) and done == len(s.required_indices(0))


def test_hold_overwrites_hidden_and_one_undo_restores(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    s.set_click(0, 0, 700.0, 500.0)
    s.set_click(0, 100, 702.0, 502.0)
    s.set_hidden(0, 200)
    s.set_hidden(0, 252)
    win.ctrl.commit("clicks")
    cp.enter()
    assert s.required_indices(0) == [0] + list(range(100, 201)) + [252]       # 100c|200h: second pass
    cp.go(cp.seq.index((0, 200)))
    cp.rate.setValue(30)
    c = cp.canvas
    q = QPoint(c.width() // 2 + 60, (c.height() + c.STRIP) // 2 + 40)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, q)
    wait_until(lambda: cp.run is not None, 3, "hold to start")
    # the press overwrote the hidden mark at 200: 101..199 are no longer required, 200c|252h now is
    assert 200 in s.videos[0].clicks and s.required_indices(0)[-3:] == [250, 251, 252]
    moves = iter(range(10**6))

    def moved_and_done():
        QTest.mouseMove(c, q + QPoint(next(moves) % 7, 3))   # keep the cursor live over the image
        return cp.run["done"]
    wait_until(moved_and_done, 8, "hold to reach the last frame")
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, q)
    pump(5)
    assert s.videos[0].hidden == set() and sorted(s.videos[0].clicks) == [0, 100] + list(range(200, 253))
    cp.undo()                                             # the whole hold in one step
    assert s.videos[0].hidden == {200, 252} and sorted(s.videos[0].clicks) == [0, 100]


def test_longest_crop_no_data_frames_are_not_navigable(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)
    win.goto(Stage.END)
    win.pages[Stage.END]._choice_changed("pick")
    starts = [14, 31, 6]
    mark_ends(win, [0, 1, 2], starts, [100, 120, 281 - 6])  # video 2 to its last frame -> the longest
    L = s.common_length()
    assert L == 276 and s.limiting_videos() == [2]
    assert s.data_length(1) == 284 - 31 and s.data_length(0) == 287 - 14   # files end before L
    assert "longest breath: 40°" in win.pages[Stage.END].length_text()
    assert "file ends early" in win.pages[Stage.END].length_text()
    assert win.goto(Stage.CLICK)
    n1 = s.data_length(1)
    assert max(k for i, k in cp.seq if i == 1) == n1 - 1 == s.grid_indices(1)[-1]
    assert max(k for i, k in cp.seq if i == 2) == L - 1
    cp.go(cp.seq.index((1, n1 - 1)))
    assert cp.track.states[n1] == NO_DATA and len(cp.track.states) == L
    assert f"(file ends at {n1})" in cp.canvas.caption
    cp.go_frame(L - 1)                                    # a track click past the file: nearest frame with data
    assert cp.seq[cp.idx] == (1, n1 - 1)
    cp.track.repaint()
