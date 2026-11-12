"""A theme toggle restyles only, without redoing work: no app-wide stylesheet, no re-fusion or model reset on
Results, no refresh of hidden pages, themed icons rendered once per theme."""
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from pigmotion.gui import icons, theme
from pigmotion.gui.pages import results_page
from pigmotion.gui.walkthrough import click_videos, mark_starts, settle
from pigmotion.session import Stage

VIDEOS = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))
needs_videos = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")


def _toggle_twice():
    m = theme.manager()
    m.toggle()
    m.toggle()


def test_sheet_lives_on_window_not_app(win):
    _toggle_twice()
    m = theme.manager()
    assert QApplication.instance().styleSheet() == ""          # app-level setStyleSheet repolishes everything
    assert win.styleSheet() == m.sheet and m.sheet


def test_icons_rendered_once_per_theme(win, monkeypatch):
    _toggle_twice()                                              # both themes now cached
    calls = []
    real = icons._render
    monkeypatch.setattr(icons, "_render", lambda *a: calls.append(a) or real(*a))
    _toggle_twice()
    assert calls == []


@needs_videos
def test_toggle_on_results_does_not_recompute_or_reset(win, tmp_path, monkeypatch):
    win.ctrl.new_session(VIDEOS[:3], spacing_deg=60.0, path=tmp_path / "t.session.json")
    settle(win)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    s = win.ctrl.session
    s.set_stride(100)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    click_videos(win, [0, 1])
    assert win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    assert rp.model.rowCount() == s.common_length()
    fused, resets, refreshed = [], [], []
    real = results_page.fuse_session
    monkeypatch.setattr(results_page, "fuse_session", lambda *a, **k: fused.append(1) or real(*a, **k))
    rp.model.modelReset.connect(lambda: resets.append(1))
    hidden = win.pages[Stage.CLICK]
    monkeypatch.setattr(hidden, "_update_table", lambda: refreshed.append(1))
    w0 = [rp.table.columnWidth(c) for c in range(rp.model.columnCount() - 1)]   # last one stretches
    for _ in range(2):
        theme.manager().toggle()
        assert theme.tokens()["success"] in rp.check_lbl.text()    # visible page still re-coloured
    assert fused == [] and resets == [] and refreshed == []
    assert [rp.table.columnWidth(c) for c in range(rp.model.columnCount() - 1)] == w0
