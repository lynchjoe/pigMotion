"""3D trajectory viewer: projection maths, interaction, playback, sync with the Results table, painting."""
from pathlib import Path

import numpy as np
import pytest

VIDEOS = sorted((Path(__file__).resolve().parents[1] / "angular_videos").glob("*.mp4"))


def _xyz(L=40):
    k = np.arange(L)
    ph = 2 * np.pi * k / (L - 1)
    return np.column_stack([10 * np.sin(ph), 4 * (1 - np.cos(ph)), 20 * np.sin(ph / 2)])


def _dispose(w):
    """Standalone widgets: delete through Qt (as conftest's win fixture does), not by Python GC at exit."""
    from PySide6.QtCore import QCoreApplication, QEvent
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_basis_maps_axes_where_expected():
    from pigmotion.gui.view3d import DEFAULT_AZ, DEFAULT_EL, basis
    right, up, toward = basis(0, 0)
    np.testing.assert_allclose([right, up, toward], [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-12)
    right, up, toward = basis(0, 90)                           # from +z: x right, y up
    np.testing.assert_allclose([right, up], [[1, 0, 0], [0, 1, 0]], atol=1e-12)
    right, _, _ = basis(-90, 0)
    np.testing.assert_allclose(right, [0, 1, 0], atol=1e-12)   # azimuth -90: +y to the right
    for az, el in ((DEFAULT_AZ, DEFAULT_EL), (17.0, -40.0), (123.0, 80.0)):
        B = basis(az, el)
        np.testing.assert_allclose(B @ B.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.cross(B[0], B[1]), B[2], atol=1e-12)   # right-handed
    assert basis(DEFAULT_AZ, DEFAULT_EL)[1, 2] < -0.5          # +z (deeper) points down at the default view


def test_drag_wheel_reset_and_screen_direction(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from pigmotion.gui.view3d import DEFAULT_AZ, DEFAULT_EL, EL_LIMIT, Trajectory3D
    v = Trajectory3D()
    v.resize(400, 300)
    v.set_data(_xyz())
    a = v.to_screen([0, 0, 0])
    b = v.to_screen([0, 0, 10])
    assert b.y() > a.y()                                       # +z drawn downward
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
    QTest.mouseMove(v, QPoint(240, 170))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(240, 170))
    assert v.az == pytest.approx(DEFAULT_AZ - 20) and v.el == pytest.approx(DEFAULT_EL + 10)
    v.set_view(v.az, 500)
    assert v.el == EL_LIMIT
    v.set_view(v.az, -500)
    assert v.el == -EL_LIMIT
    v.set_view(v.az, v.el, 3.0)
    QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))
    assert (v.az, v.el, v.zoom) == (DEFAULT_AZ, DEFAULT_EL, 1.0)
    _dispose(v)


def test_play_advances_loops_and_stops_when_hidden(app):
    from pigmotion.gui.view3d import Trajectory3DPanel
    from pigmotion.gui.walkthrough import pump, wait_until
    p = Trajectory3DPanel()
    p.resize(500, 400)
    p.show()
    p.set_data(_xyz(6), fps=200.0)
    p.speed.setCurrentIndex(3)                                 # 2x -> 2.5 ms, clamped to 10 ms
    p.toggle_play()
    assert p.playing
    seen = set()
    wait_until(lambda: seen.add(p.view.frame) or len(seen) == 6, 5, "frames to cycle")
    assert p.slider.value() == p.view.frame
    p.hide()
    assert not p.playing
    p.show()
    p.slider.setValue(3)
    assert p.view.frame == 3
    p.view.set_frame(5)
    p._tick()
    assert p.view.frame == 1                                   # closed loop: L-1 is frame 0, so play wraps to 1
    p.view.set_frame(9)                                        # wraps
    assert p.view.frame == 3 and p.slider.value() == 3
    pump(5)
    _dispose(p)


def test_paints_bridged_empty_and_both_themes(app):
    from pigmotion.gui import theme
    from pigmotion.gui.view3d import Trajectory3DPanel
    p = Trajectory3DPanel()
    p.resize(520, 420)
    p.show()
    xyz = _xyz()
    bridged = np.zeros(len(xyz), bool)
    bridged[10:15] = True
    seen = np.ones((3, len(xyz)), bool)
    seen[1, 10:20] = False
    p.set_data(xyz, bridged, seen, [0.0, 60.0, 120.0], False, "mm", 30.0)
    p.planes.setChecked(True)
    p.view.set_frame(12)
    for mode in ("light", "dark"):
        theme.manager().set_mode(mode)
        img = p.view.grab().toImage()
        cols = {img.pixel(x, y) for x in range(0, img.width(), 7) for y in range(0, img.height(), 7)}
        assert len(cols) > 20, mode                            # something besides the background
    for data in (np.zeros((0, 3)), np.full((5, 3), np.nan), xyz[:1]):
        p.set_data(data)
        p.view.grab()
    _dispose(p)


@pytest.mark.skipif(not VIDEOS, reason="example videos missing")
def test_results_table_and_3d_marker_stay_in_sync(win, tmp_path):
    from pigmotion.gui.walkthrough import click_videos, mark_starts, settle
    from pigmotion.session import Stage
    win.ctrl.new_session([str(p) for p in VIDEOS[:3]], spacing_deg=40.0, path=tmp_path / "v.session.json")
    settle(win)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    win.ctrl.session.set_stride(40)
    win.ctrl.commit("stride")
    win.goto(Stage.CLICK)
    click_videos(win, [0, 1, 2], hide=True)
    win.ctrl.session.x_positive = "right"
    assert win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    assert rp.tabs.currentIndex() == 0 and rp.tabs.tabText(1) == "3D"        # default tab unchanged
    rp.tabs.setCurrentIndex(1)
    assert np.isfinite(rp.view3d.view.xyz).all() and len(rp.view3d.view.xyz) == rp.result.length
    rp.table.selectRow(17)
    assert rp.view3d.view.frame == 17 and rp.trace.cursor == 17 and rp.xy.current == 17
    rp.view3d.slider.setValue(30)
    assert rp.table.currentIndex().row() == 30 and rp.trace.cursor == 30
    rp.view3d.toggle_play()
    win.goto(Stage.CLICK)                                      # leaving the page hides the tab: playback stops
    assert not rp.view3d.playing
