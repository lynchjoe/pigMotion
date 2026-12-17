"""Click page: the live fusion runs on a worker thread, one solve at a time, and ends on the latest labels."""
import threading
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPointF

from pigmotion.gui.pages import click_page
from pigmotion.gui.walkthrough import mark_starts, pump, settle, wait_until
from pigmotion.session import Stage

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
pytestmark = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")


def _to_click(win, tmp_path, stride=10):
    win.ctrl.new_session(VIDEOS[:3], spacing_deg=60.0, path=tmp_path / "f.session.json")
    settle(win)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    win.ctrl.session.set_stride(stride)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    return cp


def test_fusion_runs_off_the_gui_thread(win, tmp_path, monkeypatch):
    cp = _to_click(win, tmp_path)
    threads = []
    real = click_page.fuse_session
    monkeypatch.setattr(click_page, "fuse_session",
                        lambda *a, **k: threads.append(threading.current_thread()) or real(*a, **k))
    cp.place(QPointF(500, 400))
    wait_until(lambda: cp.fusion_idle() and threads, 5, "live fusion")
    assert threading.main_thread() not in threads
    assert cp.result is not None and int(cp.result.used.sum()) == 1


def test_clicks_during_a_slow_solve_do_not_block_and_coalesce(win, tmp_path, monkeypatch):
    cp = _to_click(win, tmp_path)
    gate, seen = threading.Event(), []
    real = click_page.fuse_session

    def slow(s, **k):
        seen.append(sum(len(v.clicks) for v in s.videos))    # labels in the snapshot this solve reads
        gate.wait(10)
        return real(s, **k)
    monkeypatch.setattr(click_page, "fuse_session", slow)
    before = cp.result                                       # the empty fit from entering the page
    try:
        cp.place(QPointF(500, 400))
        wait_until(lambda: len(seen) == 1, 5, "first solve to start")
        for j in range(5):                                   # the solve is stuck; clicks still go through
            cp.place(QPointF(501 + j, 400))
            pump(40)                                         # past the 30 ms debounce each time
        assert len(win.ctrl.session.videos[0].clicks) == 6 and len(seen) == 1 and cp.result is before
    finally:
        gate.set()
    wait_until(cp.fusion_idle, 5, "live fusion")
    assert seen == [1, 6]                                    # one re-run, on the labels as they are now
    assert np.isfinite(cp.result.tracks_px[0, :, 0]).sum() > 1


def test_result_of_a_replaced_session_is_dropped(win, tmp_path, monkeypatch):
    cp = _to_click(win, tmp_path)
    cp.place(QPointF(500, 400))
    wait_until(lambda: cp.fusion_idle() and cp.result is not None, 5, "live fusion")
    gate = threading.Event()
    real = click_page.fuse_session
    monkeypatch.setattr(click_page, "fuse_session", lambda *a, **k: gate.wait(10) and real(*a, **k))
    cp.place(QPointF(510, 400))
    wait_until(lambda: cp._fusing, 5, "solve to start")
    win.ctrl.new_session(VIDEOS[:2], spacing_deg=90.0, path=tmp_path / "g.session.json")
    assert cp.result is None
    gate.set()
    wait_until(lambda: not cp._fusing, 5, "solve to end")
    pump(50)
    assert cp.result is None
