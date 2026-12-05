"""Regression tests for the review fix round (IDs refer to the review list: A*, B*, C*, D*).

Inputs go through real widget events (QTest mouse/keys) where feasible; expected values are computed by hand
from the view transform or the frame numbers we chose.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pigmotion.gui import theme  # noqa: E402
from pigmotion.gui.timeline import StackRow, TrackStack  # noqa: E402
from pigmotion.gui.walkthrough import (DEMO_STARTS, click_videos, mark_ends, mark_starts, pump, settle,  # noqa: E402
                                       wait_until)
from pigmotion.session import Session, Stage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = sorted(str(p) for p in (ROOT / "angular_videos").glob("*.mp4"))
needs_videos = pytest.mark.skipif(len(VIDEOS) < 4, reason="example videos missing")


def _open(win, tmp_path, idx=(0, 1, 2), spacing=60.0):
    win.ctrl.new_session([VIDEOS[i] for i in idx], spacing_deg=spacing, path=tmp_path / "t.session.json")
    settle(win)
    return win.ctrl.session


def _to_click(win, tmp_path, stride=40, idx=(0, 1, 2)):
    s = _open(win, tmp_path, idx)
    win.goto(Stage.START)
    mark_starts(win, list(range(len(idx))))
    assert win.goto(Stage.END)
    s.set_stride(stride)
    win.ctrl.commit("stride")
    assert win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    settle(win, cp.canvas)
    return s, cp


def _click_at_image(canvas, x, y, dbl=False):
    """Click where image point (x, y) is drawn; returns the image point the integer widget pixel maps to."""
    w = canvas.to_widget(QPointF(x, y)).toPoint()
    (QTest.mouseDClick if dbl else QTest.mouseClick)(canvas, Qt.LeftButton, Qt.NoModifier, w)
    pump(5)
    p = canvas.to_image(QPointF(w))
    return round(p.x(), 2), round(p.y(), 2)


def _key(widget, key, text="", repeat=False, mods=Qt.NoModifier):
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, key, mods, text, repeat))
    pump(5)


# -- B1 ---------------------------------------------------------------------------------------
@needs_videos
def test_B1_undo_history_dropped_after_start_change(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)
    a = _click_at_image(cp.canvas, 700, 500)        # (0, 0): None -> A
    cp.go(cp.seq.index((0, 0)))
    settle(win, cp.canvas)
    w0 = cp.canvas.to_widget(QPointF(*a)).toPoint()
    w1 = QPoint(w0.x() + 40, w0.y())
    QTest.mousePress(cp.canvas, Qt.LeftButton, Qt.NoModifier, w0)      # drag A -> A2: undo entry (A -> A2)
    QTest.mouseMove(cp.canvas, w1)
    QTest.mouseRelease(cp.canvas, Qt.LeftButton, Qt.NoModifier, w1)
    pump(5)
    p1 = cp.canvas.to_image(QPointF(w1))
    assert s.videos[0].clicks == {0: (round(p1.x(), 2), round(p1.y(), 2))}
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    QTest.keyClick(sp.view, Qt.Key_Right)           # 14 -> 15
    answers.queue.append(True)                      # "Move start and discard 1 clicks"
    QTest.keyClick(sp.view, Qt.Key_M)
    assert s.videos[0].start == DEMO_STARTS[0] + 1 and s.videos[0].clicks == {}
    assert "start frame 14 → frame 15" in answers.log[0][1] and "1 frame label" in answers.log[0][1]
    win.goto(Stage.CLICK)
    cp.go(cp.seq.index((0, 0)))
    settle(win, cp.canvas)
    b = _click_at_image(cp.canvas, 900, 600)        # new click under the new start
    assert s.videos[0].clicks == {0: b}
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)
    assert s.videos[0].clicks == {}
    QTest.mouseClick(cp.undo_btn, Qt.LeftButton)    # a stale entry would bring back A (picked at frame 14)
    assert s.videos[0].clicks == {}


# -- B2 ---------------------------------------------------------------------------------------
@needs_videos
def test_B2_held_keys_do_not_repeat(win, tmp_path):
    s = _open(win, tmp_path)
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(20)
    settle(win, sp.view)
    for rep in (False, True, True):
        _key(sp.view, Qt.Key_M, "m", rep)
    assert [v.start for v in s.videos] == [20, None, None]
    for rep in (False, True, True):
        _key(sp.view, Qt.Key_Space, " ", rep)
    assert sp.playing is True                       # toggled once, not three times
    sp.stop()


# -- A2 (GUI path) ----------------------------------------------------------------------------------
@needs_videos
def test_A2_start_past_stale_end_in_crop_mode(win, tmp_path, answers):
    s = _open(win, tmp_path)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    win.goto(Stage.END)
    ep = win.pages[Stage.END]
    ep._choice_changed("pick")
    mark_ends(win, [0, 1, 2])
    answers.queue.append(True)                      # switching back to crop may discard nothing; allow
    ep._choice_changed("crop")
    answers.queue.clear()
    old_end = s.videos[0].end
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(old_end + 5)
    settle(win, sp.view)
    sp.mark()
    assert s.videos[0].start == old_end + 5 and s.videos[0].end is None


# -- B4 ---------------------------------------------------------------------------------------
@needs_videos
def test_B4_demo_reopens_instead_of_overwriting(win, tmp_path, monkeypatch, answers):
    import pigmotion.gui.mainwindow as mw
    monkeypatch.setattr(mw, "autosave_dir", lambda: tmp_path)
    folder = tmp_path / "vids"
    folder.mkdir()
    for p in VIDEOS[:2]:
        os.symlink(p, folder / Path(p).name)
    win.load_demo(folder)
    settle(win)
    win.goto(Stage.START)
    mark_starts(win, [0], starts=[23])
    win.load_demo(folder)                           # second run: picks survive
    settle(win)
    assert win.ctrl.session.videos[0].start == 23
    assert json.loads((tmp_path / "demo.session.json").read_text())["videos"][0]["start"] == 23
    answers.queue.append(False)                     # "Start over" cancelled -> still kept
    win.load_demo(folder, fresh=True)
    assert win.ctrl.session.videos[0].start == 23
    answers.queue.append(True)
    win.load_demo(folder, fresh=True)
    settle(win)
    assert win.ctrl.session.videos[0].start is None


# -- B5 ---------------------------------------------------------------------------------------
@needs_videos
def test_B5_fast_second_click_is_not_dropped(win, tmp_path):
    s, cp = _to_click(win, tmp_path, stride=40)
    i0 = cp.idx
    c = cp.canvas
    w = c.to_widget(QPointF(650, 450)).toPoint()
    p0 = c.to_image(QPointF(w))
    p0 = (round(p0.x(), 2), round(p0.y(), 2))
    # through the QWindow so Qt itself turns the second press into Press/Release/DblClick/Release
    wh, pt = win.windowHandle(), c.mapTo(win, w)
    QTest.mousePress(wh, Qt.LeftButton, Qt.NoModifier, pt, 10)
    QTest.mouseRelease(wh, Qt.LeftButton, Qt.NoModifier, pt, 30)
    QTest.mousePress(wh, Qt.LeftButton, Qt.NoModifier, pt, 60)
    QTest.mouseRelease(wh, Qt.LeftButton, Qt.NoModifier, pt, 30)
    pump(10)
    assert cp.idx == i0 + 2
    req = s.required_indices()
    assert s.videos[0].clicks == {req[0]: p0, req[1]: p0}


# -- B6 ---------------------------------------------------------------------------------------
@needs_videos
def test_B6_space_pan_resets_when_focus_leaves(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    c = cp.canvas
    c.setFocus()
    QTest.keyPress(c, Qt.Key_Space)
    assert c._space
    cp.stride.setFocus()                            # release arrives elsewhere
    pump(5)
    QTest.keyRelease(cp.stride, Qt.Key_Space)
    assert not c._space
    p = _click_at_image(c, 640, 480)
    assert s.videos[0].clicks[0] == p


# -- B7 ---------------------------------------------------------------------------------------
@needs_videos
def test_B7_cancel_leaves_end_and_clicks_untouched(win, tmp_path, answers):
    s = _open(win, tmp_path)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])
    win.goto(Stage.END)
    win.pages[Stage.END]._choice_changed("pick")
    mark_ends(win, [0, 1, 2])
    s.set_click(0, 0, 5.0, 6.0)
    win.ctrl.commit("clicks")
    end0 = s.videos[0].end
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(end0 + 4)
    settle(win, sp.view)
    answers.queue.append(False)
    sp.mark()
    assert "end frame will be cleared" in answers.log[-1][1]
    assert (s.videos[0].start, s.videos[0].end, s.videos[0].clicks) == (DEMO_STARTS[0], end0, {0: (5.0, 6.0)})
    on_disk = Session.load(win.ctrl.path).videos[0]
    assert (on_disk.start, on_disk.end) == (DEMO_STARTS[0], end0)


# -- B8 ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("txt", [
    "[]", '{"version": 1, "videos": [', '{"version": 1, "videos": [{"path": "/a", "angle_deg": 0, "clicks": {"0": []}}]}',
    '{"version": 1, "videos": [{"path": "/a", "angle_deg": 0, "start": "12"}]}', '{"version": 1, "videos": null}',
])
def test_B8_malformed_session_is_reported_not_raised(win, tmp_path, txt):
    p = tmp_path / "bad.json"
    p.write_text(txt)
    assert win.open_session(p) is False
    pump(10)
    assert win.current_page().stage == Stage.IMPORT


def test_B8_bad_last_session_never_blocks_launch(win, tmp_path):
    p = tmp_path / "last.json"
    p.write_text("[]")
    QSettings().setValue("last_session", str(p))
    assert win.restore_last_session() is False
    assert QSettings().value("last_session") == ""
    assert win.ctrl.session.videos == []


# -- B9 ---------------------------------------------------------------------------------------
@needs_videos
def test_B9_save_as_unwritable_keeps_old_target_and_close_warns(win, tmp_path, monkeypatch):
    _open(win, tmp_path, (0, 1))
    good = win.ctrl.path
    assert win.ctrl.save_as("/nonexistent_dir/x.session.json") is False
    assert win.ctrl.path == good and Session.load(good).videos
    win.ctrl.path = Path("/nonexistent_dir/y.session.json")   # e.g. the folder vanished
    win.ctrl.commit("stride")
    assert win.ctrl.last_save_ok is False
    assert "Autosave failed" in win.path_lbl.text()
    asked = []
    monkeypatch.setattr(win, "confirm_close_unsaved", lambda: asked.append(1) or False)
    win.close()
    assert asked == [1] and win.isVisible()
    win.ctrl.path = good


# -- B11 --------------------------------------------------------------------------------------
@needs_videos
def test_B11_no_clicks_on_a_video_without_picture(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    win.ctrl.pool._close(s.videos[1].path)         # video 1 becomes unavailable
    cp.go(cp.seq.index((1, 0)))
    assert cp.canvas.full_image() is None and s.videos[1].name in cp.canvas.placeholder
    c = cp.canvas
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, QPoint(c.width() // 2, c.height() // 2))
    pump(5)
    assert s.videos[1].clicks == {}


# -- B12 --------------------------------------------------------------------------------------
@needs_videos
def test_B12_stride_box_ignores_wheel_and_returns_focus(win, tmp_path):
    s, cp = _to_click(win, tmp_path, stride=4)
    sb = cp.stride
    cp.canvas.setFocus()
    ev = QWheelEvent(QPointF(5, 5), QPointF(sb.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, 120),
                     Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(sb, ev)
    assert sb.value() == 4 and s.stride == 4
    sb.setFocus()
    QTest.keyClick(sb, Qt.Key_Up)
    QTest.keyClick(sb, Qt.Key_Return)
    pump(5)
    assert s.stride == 5 and QApplication.focusWidget() is cp.canvas
    i0 = cp.idx
    QTest.keyClick(cp.canvas, Qt.Key_Right)         # arrows navigate again, not the spin box
    assert cp.idx == i0 + 1 and s.stride == 5


# -- B13 --------------------------------------------------------------------------------------
@needs_videos
def test_B13_export_caveats(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path)
    click_videos(win, [0])
    win.pages[Stage.ORIENT].set_side("right")
    win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    cav = rp.export_caveats()
    assert cav[0].startswith("Only 1 of 3 videos are fused (000_cropped.mp4)")
    assert "020_cropped.mp4, 040_cropped.mp4" in cav[0]
    # a lone 0° video: motion perpendicular to its plane (y) is not observed -- said in caveat and checklist
    assert len(cav) == 2 and cav[1].startswith("Only one probe angle (0°): motion perpendicular")
    assert "Only one probe angle (0°)" in rp.check_lbl.text()
    assert "Fused from 1 of 3 videos: 0°" in rp.used_lbl.text()
    # the button path (asks, Cancel writes nothing) is test_fixround_review::test_B13_export_button_...


# -- B14 --------------------------------------------------------------------------------------
def test_B14_decoder_thread_joined_and_clamp_convention(app):
    from pigmotion.gui.controller import SessionController
    from pigmotion.gui.imageview import ImageView
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QImage
    c = SessionController()
    c.shutdown()
    assert not c.frames._t.is_alive()
    v = ImageView()
    v.set_image(QImage(100, 50, QImage.Format_RGB888))
    p = v.clamp_point(QPointF(150, -3))
    assert (p.x(), p.y()) == pytest.approx((100 - 1e-3, 0.0))
    assert v.in_image(p) and not v.in_image(QPointF(100, 0))


# -- C1 ---------------------------------------------------------------------------------------
def test_C1_stack_scrolls_with_pinned_ruler(app):
    st = TrackStack()
    st.resize(900, 200)
    st.show()
    rows = [StackRow(index=i, label=f"{10 * i}°", name=f"v{i}", n=200, start=10 + i) for i in range(18)]
    rows[17].current = True
    st.set_rows(rows, 18, 150, 30.0)
    pump(5)
    assert st._row_h() == TrackStack.MIN_ROW and st.scrollable() and st.sb.isVisible()
    # current (last) row auto-scrolled into view
    assert st.sb.value() == st.sb.maximum() > 0
    got = []
    st.rowClicked.connect(got.append)
    r = st._row_rect(16)
    assert r.top() >= st.RULER                      # rows never overlap the pinned ruler
    QTest.mouseClick(st, Qt.LeftButton, Qt.NoModifier, QPoint(40, int(r.center().y())))
    assert got == [16]
    st.sb.setValue(0)
    QTest.mouseClick(st, Qt.LeftButton, Qt.NoModifier, QPoint(40, int(st._row_rect(0).center().y())))
    assert got == [16, 0]


# -- C4 ---------------------------------------------------------------------------------------
@needs_videos
def test_C4_item_colours_follow_theme(win, tmp_path):
    theme.manager().set_mode("light")
    s, cp = _to_click(win, tmp_path)
    click_videos(win, [0])
    pump(50)
    theme.manager().set_mode("dark")
    pump(10)
    assert cp.table.item(0, 0).text() == "✓"
    assert cp.table.item(0, 0).foreground().color().name().upper() == theme.TOKENS["dark"]["success"]
    win.goto(Stage.IMPORT)
    theme.manager().set_mode("light")
    pump(10)
    imp = win.pages[Stage.IMPORT]
    assert imp.table.item(0, 6).foreground().color().name().upper() == theme.TOKENS["light"]["success"]
    theme.manager().set_mode("dark")
    pump(10)
    assert imp.table.item(0, 6).foreground().color().name().upper() == theme.TOKENS["dark"]["success"]


# -- C6 ---------------------------------------------------------------------------------------
@needs_videos
def test_C6_offgrid_clicks_reported_and_deletable(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path, stride=1)
    _click_at_image(cp.canvas, 600, 500)            # k=0
    _click_at_image(cp.canvas, 610, 505)            # k=1 (auto-advanced)
    _click_at_image(cp.canvas, 615, 507)            # k=2
    assert sorted(s.videos[0].clicks) == [0, 1, 2]
    cp.stride.setValue(2)                           # required 0, 2, 4, ... -> k=1 is off-grid
    pump(5)
    assert cp.offgrid() == {0: [1]}
    assert cp.offgrid_lbl.text() == "1 extra off-grid label (still used for the trajectory)"
    assert cp.offgrid_btn.isVisible()
    answers.queue.append(True)
    cp.offgrid_btn.click()
    assert sorted(s.videos[0].clicks) == [0, 2] and not cp.offgrid_lbl.isVisible()


# -- C7 / C8 ----------------------------------------------------------------------------------
@needs_videos
def test_C7_C8_results_before_orientation_and_single_video_rms(win, tmp_path):
    s, cp = _to_click(win, tmp_path)
    click_videos(win, [0])
    wait_until(lambda: cp.result is not None and int(cp.result.used.sum()) == 1, 5, "live fusion")
    done, lat, dep = cp.table_values()[0]           # one view: fit residuals still measure pick noise
    from pigmotion.fusion import fuse_session
    ref = fuse_session(s, include_incomplete=True)   # what the live panel fuses, computed independently
    assert (done, lat, dep) == ("✓", f"{ref.lateral_rms_px[0]:.2f}", f"{ref.depth_rms_px[0]:.2f}")
    # the synthetic picks carry 1.2 px noise (walkthrough.click_videos); the residuals the fit leaves are a
    # fraction of that, never more
    assert 0.05 < ref.lateral_rms_px[0] < 1.2 and 0.05 < ref.depth_rms_px[0] < 1.2
    win.goto(Stage.EXPORT)
    rp = win.pages[Stage.EXPORT]
    assert rp.banner.isVisible() and "x/y sign provisional" in rp.banner.text()
    m = rp.model
    assert [m.headerData(c, Qt.Horizontal) for c in range(5)] == ["frame", "t (s)", "x (px)*", "y (px)*", "z (px)"]
    assert rp.res_table.item(0, 2).text() == dep
    assert rp.res_lbl.text().startswith("Overall lateral")
    assert not rp.export_btn.isEnabled() and "+x direction not labelled" in rp.block_lbl.text()
    win.pages[Stage.ORIENT].set_side("right")
    win.goto(Stage.EXPORT)
    assert not rp.banner.isVisible() and m.headerData(2, Qt.Horizontal) == "x (px)"
    assert rp.export_btn.isEnabled()


# -- D10 --------------------------------------------------------------------------------------
@needs_videos
def test_D10_scale_third_click_keeps_calibration_and_plausibility(win, tmp_path):
    _open(win, tmp_path, (0, 1))
    win.goto(Stage.SCALE)
    sc = win.pages[Stage.SCALE]
    settle(win, sc.canvas)
    p1 = _click_at_image(sc.canvas, 1427, 147)
    p2 = _click_at_image(sc.canvas, 1427, 707)
    assert sc.s.scale.p1 == p1 and sc.s.scale.p2 == p2
    _click_at_image(sc.canvas, 400, 400)            # stray third click
    assert sc.s.scale.p1 == p1 and sc.s.scale.p2 == p2
    sc.unit.setCurrentText("cm")
    sc.dist.setValue(10.0)
    d = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    assert sc.s.scale.mm_per_px == pytest.approx(100 / d)
    assert not sc.plaus_lbl.isVisible()
    sc.unit.setCurrentText("mm")                    # 10 mm over ~560 px: ~0.018 mm/px -> suspicious
    assert sc.s.scale.mm_per_px == pytest.approx(10 / d)
    assert sc.plaus_lbl.isVisible() and "Check the units" in sc.plaus_lbl.text()


# -- D11 --------------------------------------------------------------------------------------
@needs_videos
def test_D11_home_end_stay_in_video_shift_goes_global(win, tmp_path):
    s, cp = _to_click(win, tmp_path, stride=40)
    req = s.required_indices()
    cp.go(cp.seq.index((1, req[2])))
    c = cp.canvas
    QTest.keyClick(c, Qt.Key_Home)
    assert cp.seq[cp.idx] == (1, 0)
    QTest.keyClick(c, Qt.Key_End)
    assert cp.seq[cp.idx] == (1, req[-1])
    QTest.keyClick(c, Qt.Key_Home, Qt.ShiftModifier)
    assert cp.idx == 0
    QTest.keyClick(c, Qt.Key_End, Qt.ShiftModifier)
    assert cp.seq[cp.idx] == (2, req[-1])


# -- D13 --------------------------------------------------------------------------------------
@needs_videos
def test_D13_undo_last_start_mark(win, tmp_path):
    s = _open(win, tmp_path)
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(0)
    sp.seek(12)
    settle(win, sp.view)
    QTest.keyClick(sp.view, Qt.Key_M)
    assert s.videos[0].start == 12 and sp.cur == 1
    sp.seek(40)
    settle(win, sp.view)
    QTest.keyClick(sp.view, Qt.Key_M)
    assert [v.start for v in s.videos] == [12, 40, None]
    win.undo_act.trigger()                          # Edit → Undo (⌘/Ctrl+Z)
    assert [v.start for v in s.videos] == [12, None, None] and sp.cur == 1
    win.undo_act.trigger()
    assert [v.start for v in s.videos] == [None, None, None]
    assert Session.load(win.ctrl.path).videos[0].start is None


# -- A4 / A5 / D3 / D4 (GUI side) ----------------------------------------------------------------
@needs_videos
def test_A5_add_keeps_angles_explicit_respacing_confirms(win, tmp_path, answers):
    s = _open(win, tmp_path, (0, 2, 3))             # 000, 040, 060
    s.set_fixed_spacing(60.0)
    win.ctrl.commit("angles")
    s.videos[1].start = 5                           # 040 (at 60°) carries a pick
    imp = win.pages[Stage.IMPORT]
    imp.refresh("angles")
    added, _ = imp.add_paths([VIDEOS[1]])           # 020: filename angle 20 is free -> used as is
    assert added == [1] and answers.log == []
    assert [v.angle_deg for v in s.videos] == [0, 20, 60, 120] and s.angle_mode == "custom"
    assert imp.r_custom.isChecked()
    answers.queue.append(False)                     # user re-applies fixed 60° spacing, then declines
    QTest.mouseClick(imp.r_fixed, Qt.LeftButton)
    assert "040_cropped.mp4: 60° → 120°" in answers.log[0][1] and "stay valid" in answers.log[0][1]
    assert "060_cropped.mp4" not in answers.log[0][1]    # no picks -> not listed
    assert [v.angle_deg for v in s.videos] == [0, 20, 60, 120] and imp.r_custom.isChecked()
    answers.queue.append(True)
    QTest.mouseClick(imp.r_fixed, Qt.LeftButton)
    assert [v.angle_deg for v in s.videos] == [0, 60, 120, 180] and s.angle_mode == "fixed"
    assert Session.load(win.ctrl.path).videos[2].angle_deg == 120


@needs_videos
def test_add_video_remaps_scale_and_resets_index_state(win, tmp_path, answers):
    s = _open(win, tmp_path, (0, 2))                # 000, 040
    s.scale.video_index = 1                          # calibrated on 040
    win.goto(Stage.START)
    mark_starts(win, [0])
    sp = win.pages[Stage.START]
    assert sp.undo_stack and sp.cur == 1
    win.goto(Stage.IMPORT)
    win.pages[Stage.IMPORT].add_paths([VIDEOS[1]])  # 020 sorts between them
    settle(win)
    assert [v.name for v in s.videos] == ["000_cropped.mp4", "020_cropped.mp4", "040_cropped.mp4"]
    assert s.videos[s.scale.video_index].name == "040_cropped.mp4"
    assert sp.undo_stack == [] and sp.cur is None
    win.goto(Stage.START)
    assert sp.cur == 1 and s.videos[1].name == "020_cropped.mp4"   # first video without a start


@needs_videos
def test_D4_skipped_files_and_A4_duplicate_warning(win, tmp_path):
    s = _open(win, tmp_path, (0, 1))
    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    imp = win.pages[Stage.IMPORT]
    added, skipped = imp.add_paths([str(txt)])
    assert added == [] and skipped == ["notes.txt"] and "Skipped 1 non-video file(s): notes.txt" in imp.last_notice
    s.set_angle(1, 180.0)                           # same axis as 0°
    win.ctrl.commit("angles")
    imp.refresh("angles")
    assert imp.angle_warn.isVisible() and "share the same axis" in imp.angle_warn.text()


def test_D3_missing_video_locate_and_remove_actions(win, tmp_path, answers):
    s = Session.from_paths([str(tmp_path / "000_gone.mp4"), str(tmp_path / "090_gone.mp4")])
    s.videos[0].clicks = {}
    p = tmp_path / "m.session.json"
    s.save(p)
    assert win.open_session(p)
    settle(win)
    imp = win.pages[Stage.IMPORT]
    # bounded waits on the exact preconditions (not on event-loop timing)
    wait_until(lambda: [win.ctrl.state(i) for i in range(2)] == ["missing", "missing"], 10, "both marked missing")
    wait_until(lambda: imp.table.rowCount() == 2 and imp.table.item(0, 6) is not None
               and imp.table.item(0, 6).text() == "Missing file", 10, "import table refreshed")
    imp.table.selectRow(0)
    wait_until(lambda: imp._selected() == [0], 5, "row 0 selected")
    assert imp.locate_btn.isEnabled() and imp.rm_btn.isEnabled()
    assert imp.table.item(0, 6).text() == "Missing file"
    imp._remove_selected()
    assert [v.name for v in win.ctrl.session.videos] == ["090_gone.mp4"]


# -- D2 ---------------------------------------------------------------------------------------
@needs_videos
def test_D2_end_pick_inline_reason_and_provisional_length(win, tmp_path, answers):
    s = _open(win, tmp_path)
    win.goto(Stage.START)
    mark_starts(win, [0, 1, 2])                      # starts 14, 31, 6
    win.goto(Stage.END)
    ep = win.pages[Stage.END]
    ep._choice_changed("pick")
    mark_ends(win, [0, 1])                           # ends 14+118=132, 31+124=155 -> lengths 119, 125
    assert ep.length_text() == "Provisional L = 125 frames (4.17 s) from 2 of 3 ends · longest breath: 20°"
    ep.load(2)
    assert ep.pos == 6 + 122 - 1                     # playhead starts at median(119, 125) frames in
    ep.seek(3)                                       # before start 6
    settle(win, ep.view)
    assert not ep.mark_btn.isEnabled() and ep.reason_lbl.text() == "Can't mark: before this video's start (frame 6)"
    QTest.keyClick(ep.view, Qt.Key_M)
    assert s.videos[2].end is None                   # no modal, no mark
    ep.seek(6 + 40 - 1)                              # 40 frames < 0.6 * 122
    settle(win, ep.view)
    assert ep.mark_btn.isEnabled() and ep.warn_lbl.text() == \
        ("Ending here gives 40 frames (others ~122). Is this the last exhalation? "
         "(This video would then play past its end to the longest breath.)")


@needs_videos
def test_D13_undo_refused_when_marked_video_was_clicked_since(win, tmp_path):
    s, cp = _to_click(win, tmp_path, stride=100)    # last mark: start of video 2 (040) = 6
    cp.go(cp.seq.index((2, 0)))
    settle(win, cp.canvas)
    p = _click_at_image(cp.canvas, 640, 420)         # picked against start 6
    win.goto(Stage.START)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    win.undo_act.trigger()
    assert s.videos[2].start == 6 and s.videos[2].clicks == {0: p}
    assert msgs[-1] == "Can't undo: that video's frames or clicks changed since the mark"
    win.undo_act.trigger()                           # history was dropped, not just skipped
    assert msgs[-1] == "Nothing to undo" and [v.start for v in s.videos] == [14, 31, 6]


@needs_videos
def test_D13_undo_refused_when_it_would_prune_later_clicks(win, tmp_path, answers):
    s, cp = _to_click(win, tmp_path, stride=100)    # L = min(287-14, 284-31, 289-6) = 253
    assert s.common_length() == 253
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    sp.load(1)
    for _ in range(11):                              # 31 -> 20 (keys), L -> min(273, 264, 283) = 264
        QTest.keyClick(sp.view, Qt.Key_Left)
    QTest.keyClick(sp.view, Qt.Key_M)
    assert s.videos[1].start == 20 and s.common_length() == 264
    s.set_click(0, 260, 600.0, 400.0)                # only exists because L grew
    win.ctrl.commit("clicks")
    msgs = []
    win.ctrl.message.connect(msgs.append)
    win.undo_act.trigger()                           # would restore 31 -> L 253 -> prune k=260
    assert s.videos[1].start == 20 and 260 in s.videos[0].clicks
    assert msgs[-1] == "Can't undo: clicks placed since the mark would be lost"
