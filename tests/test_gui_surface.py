"""Offscreen GUI tests of the surface workflow: workflow switch, Segment (detect, hand edits, re-tracking,
undo), Origin, Volume (settings, build, checklist, export). Synced lengths are a dozen frames; where a test
is not about the detector, skin.track_skin is replaced by a deterministic fake."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pigmotion import surface  # noqa: E402
from pigmotion.gui import controller  # noqa: E402
from pigmotion.gui.pages import segment_page, volume_page  # noqa: E402
from pigmotion.gui.surfaceviews import MESH_CELLS  # noqa: E402
from pigmotion.gui.walkthrough import (DEMO_SCALE, detect_skin, export_surface, mark_starts, pump, settle,  # noqa: E402
                                       setup_surface, wait_built, wait_until)
from pigmotion.session import Session, Stage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = sorted(str(p) for p in (ROOT / "angular_videos").glob("*.mp4"))
needs_videos = pytest.mark.skipif(len(VIDEOS) < 3, reason="example videos missing")

MOTION = ["Import", "Sync start", "End of slice", "Click", "Orientation", "Scale", "Width", "Results"]
SURFACE = ["Import", "Sync start", "End of slice", "Segment", "Origin", "Orientation", "Scale", "Volume"]
L = 12
ORIGIN = (722.0, 600.0)
MM = 100.0 / 560.0            # DEMO_SCALE: 10 cm over 560 px


def line(k, lift=0.0):
    """A hand-made skin line for slice k: 3 points, tilted, moving 1 px per frame."""
    return [(400.0, 330.0 + k - lift), (720.0, 340.0 + k - lift), (1040.0, 350.0 + k - lift)]


def make_session(n=2, lines=False, stage=Stage.SEGMENT, complete=False, angles=None):
    """n example videos (0, 20, 40 deg from their names, or `angles`); starts 10, 13, ...; picked ends, the
    longest breath (video 0) gives L. lines: True = line(k) everywhere, or f(i, k) -> points."""
    s = Session.from_paths(VIDEOS[:n], spacing_deg=40.0)
    s.workflow = "surface"
    s.use_end_frames = True
    for i, v in enumerate(s.videos):
        v.start = 10 + 3 * i
        v.end = v.start + L - 1 - i
        if angles is not None:
            s.set_angle(i, float(angles[i]))
    if lines:
        for i in range(n):
            for k in range(s.data_length(i)):
                s.set_profile(i, k, line(k) if lines is True else lines(i, k))
    if complete:
        s.set_origin(ORIGIN)
        s.x_positive = "right"
        s.scale.p1, s.scale.p2, s.scale.mm = DEMO_SCALE[0], DEMO_SCALE[1], 100.0
    s.stage = stage
    return s


def open_session(win, tmp_path, s, name="s.session.json"):
    p = tmp_path / name
    s.save(p)
    assert win.open_session(p)
    wait_until(lambda: win.current_page().stage == s.stage, 30, f"resume to {s.stage}")
    settle(win)
    return win.ctrl.session


@pytest.fixture
def fake_track(monkeypatch):
    """Replace the detector: frame k gets the previous line moved 1 px deeper (unseeded: line(k)). Records
    (frames, seed) per call; frames listed in `fail` are reported lost."""
    calls, fail = [], set()

    def track(get_frame, ks, seed=None, settings=None, progress=None, cancel=None, lost=None):
        ks = list(ks)
        calls.append((ks, None if seed is None else [tuple(q) for q in seed]))
        out, last = {}, seed
        for n, k in enumerate(ks):
            if cancel is not None and cancel():
                break
            get_frame(k)                                   # the real decode path
            time.sleep(track.delay)
            if k in track.crash:
                raise RuntimeError(f"decoder gave up at frame {k}")
            if k in fail and last is not None:
                lost.append(k)
            else:
                last = line(k) if last is None else [(x, y + 1.0) for x, y in last]
            out[k] = list(last)
            if progress is not None:
                progress(n + 1, len(ks))
        return out
    monkeypatch.setattr(segment_page, "track_skin", track)
    track.calls, track.fail, track.delay, track.crash = calls, fail, 0.0, set()
    return track


def idle(win):
    sp = win.pages[Stage.SEGMENT]
    wait_until(lambda: not sp.busy, 60, "skin job")
    pump(10)


def press_drag(canvas, a, b):
    """Left-drag from image point a to image point b; returns the image point the release pixel maps to."""
    wa, wb = canvas.to_widget(QPointF(*a)).toPoint(), canvas.to_widget(QPointF(*b)).toPoint()
    QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, wa)
    QTest.mouseMove(canvas, wb)
    QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, wb)
    pump(5)
    q = canvas.to_image(QPointF(wb))
    return round(q.x(), 2), round(q.y(), 2)


def click_at(canvas, x, y):
    w = canvas.to_widget(QPointF(x, y)).toPoint()
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, w)
    pump(5)
    q = canvas.to_image(QPointF(w))
    return round(q.x(), 2), round(q.y(), 2)


# -- workflow switch --------------------------------------------------------------------------------
def test_stage_lists():
    assert [controller.STAGE_TITLES[s] for s in controller.stages_for("motion")] == MOTION
    assert [controller.STAGE_TITLES[s] for s in controller.stages_for("surface")] == SURFACE
    assert controller.anytime_stages("surface") == (Stage.ORIGIN, Stage.ORIENT, Stage.SCALE)
    assert Stage.WIDTH in controller.anytime_stages("motion")


def test_new_session_switches_workflow(win):
    assert win.stepper.titles == MOTION and win.flow_lbl.text() == "Motion"
    assert win.step_lbl.text() == "Step 1 of 8"
    win.new_session("surface")
    assert win.ctrl.session.workflow == "surface" and win.stages == controller.SURFACE_STAGES
    assert win.stepper.titles == SURFACE and win.flow_lbl.text() == "Surface"
    assert "Surface" in win.windowTitle() and win.title_lbl.text() == "pigMotion · Surface"
    assert set(win.ctrl.stage_status()) == set(controller.SURFACE_STAGES)
    assert not win.goto(Stage.CLICK) and win.current_page().stage == Stage.IMPORT      # not a surface step
    assert "not a step" in win.statusBar().currentMessage()
    assert not win.pages[Stage.IMPORT].stride_card.isVisible()                         # no clicks here
    assert win.next_btn.text() == "Next: Sync start" and not win.next_btn.isEnabled()
    win.new_session()
    assert win.ctrl.session.workflow == "motion" and win.stepper.titles == MOTION
    assert win.pages[Stage.IMPORT].stride_card.isVisible()
    assert "Motion" in win.windowTitle()
    assert not win.goto(Stage.SEGMENT)
    acts = [a.text() for a in win.menuBar().actions()[0].menu().actions()]
    assert {"New motion session", "New surface session", "Open surface demo", "Start surface demo over…"} <= set(acts)


def test_cli_surface_flag(win):
    from pigmotion.gui.app import launch, parse_args
    launch(win, parse_args(["--new", "--surface"]))
    assert win.ctrl.session.workflow == "surface" and win.stepper.titles == SURFACE
    assert parse_args(["--demo", "--surface"]).surface and not parse_args(["--demo"]).surface


@needs_videos
def test_gating_and_chrome_in_surface(win, tmp_path):
    win.ctrl.new_session(VIDEOS[:2], spacing_deg=40.0, path=tmp_path / "g.session.json", workflow="surface")
    settle(win)
    st = win.ctrl.stage_status()
    assert st[Stage.ORIGIN][0] and st[Stage.SCALE][0] and st[Stage.ORIENT][0]          # any time once loaded
    assert not st[Stage.SEGMENT][0] and not st[Stage.VOLUME][0]                        # need the synced length
    assert not win.goto(Stage.SEGMENT)
    assert win.goto(Stage.START)
    mark_starts(win, [0, 1])
    assert win.pages[Stage.START].done_lbl.text().endswith("Continue to End of slice →")
    assert win.goto(Stage.END)
    assert win.pages[Stage.END].done_lbl.text() == "Ready. Continue to Segment →"
    assert win.next_btn.text() == "Next: Segment" and win.next_btn.isEnabled()
    win.step(1)
    assert win.current_page().stage == Stage.SEGMENT and win.step_lbl.text() == "Step 4 of 8"
    assert win.stepper.anytime == [False] * 4 + [True] * 3 + [False]                   # Origin, Orientation, Scale
    assert win.undo_act.isEnabled()
    st = win.ctrl.stage_status()
    assert st[Stage.VOLUME][0] and not st[Stage.SEGMENT][1]
    win.step(1)
    assert win.current_page().stage == Stage.ORIGIN
    assert win.goto(Stage.SCALE)
    assert "Required" in win.pages[Stage.SCALE].res_sub.text()
    assert json.loads((tmp_path / "g.session.json").read_text())["workflow"] == "surface"


@needs_videos
def test_open_v3_surface_then_v2_motion(win, tmp_path):
    s = open_session(win, tmp_path, make_session(lines=True, stage=Stage.ORIGIN))
    assert s.workflow == "surface" and win.stepper.titles == SURFACE
    assert win.current_page().stage == Stage.ORIGIN and s.segment_progress() == (2 * L, 2 * L)
    assert json.loads((tmp_path / "s.session.json").read_text())["version"] == 3      # surface files
    # a version-2 motion file: no workflow / profiles / origin / volume keys; its videos are the ones already
    # open, and the file has no frame counts (they must still arrive, or L stays unknown)
    m = Session.from_paths(VIDEOS[:2], spacing_deg=90.0)
    for v, st in zip(m.videos, (5, 9)):
        v.start = st
    m.stage = Stage.CLICK
    d = m.to_dict(base_dir=tmp_path)
    d["version"] = 2
    for key in ("workflow", "origin", "volume", "skin"):
        d.pop(key)
    for vd in d["videos"]:
        vd.pop("profiles"), vd.pop("pinned")
    p = tmp_path / "old.session.json"
    p.write_text(json.dumps(d))
    assert win.open_session(p)
    wait_until(lambda: win.current_page().stage == Stage.CLICK, 30, "resume to Click")
    assert win.ctrl.session.workflow == "motion" and win.stepper.titles == MOTION
    assert win.flow_lbl.text() == "Motion" and win.ctrl.session.common_length() == 275      # min(287 - 5, 284 - 9)
    win.ctrl.save()
    assert json.loads(p.read_text())["version"] == 2        # a motion session stays readable by older builds


@needs_videos
def test_surface_demo_has_its_own_file(win, tmp_path, monkeypatch):
    import pigmotion.gui.mainwindow as mw
    monkeypatch.setattr(mw, "autosave_dir", lambda: tmp_path)
    folder = tmp_path / "vids"
    folder.mkdir()
    for p in VIDEOS[:2]:
        os.symlink(p, folder / Path(p).name)
    win.load_demo(folder, workflow="surface")
    settle(win)
    assert win.ctrl.session.workflow == "surface" and win.ctrl.path == tmp_path / "demo-surface.session.json"
    assert (tmp_path / "demo-surface.session.json").exists() and not (tmp_path / "demo.session.json").exists()
    win.goto(Stage.START)
    mark_starts(win, [0], starts=[23])
    win.load_demo(folder)                                   # the motion demo is another session
    settle(win)
    assert win.ctrl.session.workflow == "motion" and win.ctrl.session.videos[0].start is None
    win.load_demo(folder, workflow="surface")
    settle(win)
    assert win.ctrl.session.videos[0].start == 23 and win.stepper.titles == SURFACE


# -- Segment ----------------------------------------------------------------------------------------
@needs_videos
def test_detect_fills_lines_and_keeps_pins(win, tmp_path):
    """The real detector on the example videos."""
    s = open_session(win, tmp_path, make_session())
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    assert sp.cur == 0 and sp.k == 0 and not sp.busy                  # nothing starts by itself
    assert s.segment_progress() == (0, 2 * L)
    assert sp.detect_btn.property("accent") is True and "No skin line" in sp.canvas.badge
    saves = []
    win.ctrl.saved.connect(saves.append)
    sp.detect()
    assert sp.busy and sp.job_row.isVisible()
    idle(win)
    assert 1 <= len(saves) <= 3                                       # per job / per second, not per frame
    assert s.is_segmented(0) and not s.videos[1].profiles and not s.videos[0].pinned
    for k in range(L):
        pts = s.videos[0].profiles[k]
        xs = [q[0] for q in pts]
        assert xs == sorted(xs) and xs[0] < 500 and xs[-1] > 950      # spans the sector's top
        assert all(280 < q[1] < 420 for q in pts)                     # the skin of 000_cropped.mp4
    assert sp.canvas.line() == s.get_profile(0, 0) and sp.canvas.badge == ""
    assert sp.table.item(0, 1).text() == "✓" and sp.table.item(1, 1).text() == f"0/{L}"
    # a hand edit, then both Detect buttons: the pinned frame is kept
    hand = [(x, y - 30.0) for x, y in s.get_profile(0, 5)]
    sp.go(5)
    sp.apply_edit(hand)
    idle(win)
    assert s.videos[0].pinned == {5}
    detect_skin(win, all_videos=True)
    assert s.get_profile(0, 5) == hand and s.videos[0].pinned == {5}
    assert s.segment_progress() == (2 * L, 2 * L) and win.ctrl.stage_status()[Stage.SEGMENT][1]
    assert sp.table.item(0, 2).text() == "1" and sp.detect_btn.property("accent") is False
    saved = Session.load(tmp_path / "s.session.json")
    assert saved.videos[0].pinned == {5} and saved.get_profile(0, 5) == hand and saved.is_segmented(1)


@needs_videos
def test_hand_edit_pins_and_retracks_only_later_frames(win, tmp_path, fake_track):
    s = open_session(win, tmp_path, make_session(lines=True))
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    c = sp.canvas
    before = {k: s.get_profile(0, k) for k in range(L)}
    other = dict(s.videos[1].profiles)
    sp.go(4)
    assert c.line() == line(4) and not c.pinned
    saves = []
    win.ctrl.saved.connect(saves.append)
    # drag the middle handle 40 px up with the mouse: one edit on release, not one per move
    end = press_drag(c, (720.0, 344.0), (720.0, 304.0))
    assert s.videos[0].pinned == {4} and c.pinned and c.sel == 1
    assert s.get_profile(0, 4) == [(400.0, 334.0), end, (1040.0, 354.0)]
    assert saves == []                                               # deferred: at most one save a second
    idle(win)
    assert fake_track.calls == [(list(range(5, L)), [(400.0, 334.0), end, (1040.0, 354.0)])]
    assert all(s.get_profile(0, k) == before[k] for k in range(4))   # forward only
    assert s.get_profile(0, 5)[1] == (end[0], end[1] + 1.0)          # seeded by the edited frame
    assert s.videos[1].profiles == other                             # the other video is not touched
    assert 1 <= len(saves) <= 2 and sp.track.pinned == {4}
    # a second pin later on: only the frames after it; the stretch 5..7 between the pins stays
    mid = {k: s.get_profile(0, k) for k in range(5, 8)}
    fake_track.calls.clear()
    sp.go(8)
    edited = [(x, y - 20.0) for x, y in s.get_profile(0, 8)]
    sp.apply_edit(edited)
    idle(win)
    assert fake_track.calls == [(list(range(9, L)), edited)]
    assert all(s.get_profile(0, k) == mid[k] for k in mid) and s.videos[0].pinned == {4, 8}
    # editing the first pin again re-tracks up to the next pin only
    fake_track.calls.clear()
    sp.go(4)
    sp.apply_edit([(x, y + 3.0) for x, y in s.get_profile(0, 4)])
    idle(win)
    assert [ks for ks, _ in fake_track.calls] == [[5, 6, 7]] and s.get_profile(0, 8) == edited
    assert "Hand-edited" in sp.state_text() and sp.canvas.badge == "Hand-edited · pinned"


@needs_videos
def test_canvas_insert_extend_delete(win, tmp_path, fake_track):
    s = open_session(win, tmp_path, make_session(lines=True))
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    c = sp.canvas
    msgs = []
    win.ctrl.message.connect(msgs.append)
    sp.go(2)
    x, _ = click_at(c, 560.0, 337.0)                 # on the line (y = 332 + 10 (x - 400) / 320 = 337): a new handle
    idle(win)
    pts = s.get_profile(0, 2)
    assert len(pts) == 4 and pts[1][0] == x and pts[1][1] == pytest.approx(332.0 + 10.0 * (x - 400.0) / 320.0, abs=0.01)
    assert s.videos[0].pinned == {2} and c.sel == 1
    click_at(c, 560.0, 500.0)                        # away from the line, inside its span: nothing
    assert s.get_profile(0, 2) == pts and msgs[-1].startswith("Drag a handle")
    far = click_at(c, 1100.0, 360.0)                 # beyond the right end: extends
    idle(win)
    assert s.get_profile(0, 2) == pts + [far]
    # the dragged handle stays between its neighbours
    end = press_drag(c, far, (300.0, 380.0))
    idle(win)
    assert s.get_profile(0, 2)[-1] == (1041.0, end[1]) and len(s.get_profile(0, 2)) == 5
    # Delete removes the selected handle, never below 2
    assert c.sel == 4
    for n in (4, 3):
        c.sel = 1
        QTest.keyClick(c, Qt.Key_Delete)
        idle(win)
        assert len(s.get_profile(0, 2)) == n
    c.sel = 1
    QTest.keyClick(c, Qt.Key_Backspace)
    idle(win)
    assert len(s.get_profile(0, 2)) == 2
    c.sel = 0
    QTest.keyClick(c, Qt.Key_Delete)
    assert len(s.get_profile(0, 2)) == 2 and "needs 2 points" in msgs[-1]


@needs_videos
def test_clear_then_click_a_line_reset_and_next(win, tmp_path, fake_track):
    s = open_session(win, tmp_path, make_session(lines=True))
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    c = sp.canvas
    sp.go(3)
    sp.clear_line()
    assert s.get_profile(0, 3) is None and s.unsegmented(0) == [3] and not sp.busy
    assert "No skin line" in c.badge and sp.state_text() == "No skin line on this frame."
    assert not win.ctrl.stage_status()[Stage.SEGMENT][1]
    a = click_at(c, 450.0, 300.0)
    assert s.get_profile(0, 3) is None and len(c.points) == 1 and "1 point placed" in c.badge
    b = click_at(c, 900.0, 320.0)
    idle(win)
    assert s.get_profile(0, 3) == [a, b] and s.videos[0].pinned == {3}        # a line once 2 points are placed
    assert fake_track.calls[-1] == (list(range(4, L)), [a, b])
    d = click_at(c, 1000.0, 330.0)                                            # next click beyond the end extends
    idle(win)
    assert s.get_profile(0, 3) == [a, b, d]
    # N: next frame without a line, this video first, then the next video
    sp.go(6)
    sp.clear_line()
    sp.go(0)
    QTest.keyClick(c, Qt.Key_N)
    assert (sp.cur, sp.k) == (0, 6)
    s.remove_profile(1, 2)
    QTest.keyClick(c, Qt.Key_N)
    assert (sp.cur, sp.k) == (1, 2)
    QTest.keyClick(c, Qt.Key_N)
    assert (sp.cur, sp.k) == (0, 6)
    # Reset to auto on the empty frame 6: it and the frames after it, from frame 5 as that is now (not a pin);
    # nothing before frame 6 changes
    before = {k: s.get_profile(0, k) for k in range(6)}
    fake_track.calls.clear()
    sp.reset_auto()
    idle(win)
    assert fake_track.calls == [(list(range(6, L)), before[5])]
    assert s.get_profile(0, 6) == [(x, y + 1.0) for x, y in before[5]]
    assert {k: s.get_profile(0, k) for k in range(6)} == before and s.videos[0].pinned == {3}
    # Reset to auto on the pinned frame 3: unpinned; frames 3.. are tracked from frame 2's line, 0..2 stay
    sp.go(3)
    fake_track.calls.clear()
    sp.reset_auto()
    assert s.videos[0].pinned == set()
    idle(win)
    assert fake_track.calls == [(list(range(3, L)), line(2))]
    assert s.get_profile(0, 3) == line(3) and not c.pinned and c.badge == ""      # line(2) one px deeper
    assert all(s.get_profile(0, k) == before[k] for k in range(3))
    # reset on frame 0: nothing before it, so it is detected unseeded
    sp.go(0)
    fake_track.calls.clear()
    sp.reset_auto()
    idle(win)
    assert fake_track.calls == [(list(range(L)), None)]


@needs_videos
def test_undo_restores_exactly_without_detecting(win, tmp_path, fake_track):
    """B4: undo puts back the edited frame and every frame its re-track overwrote; it never detects."""
    s = open_session(win, tmp_path, make_session(lines=True))
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    sp.set_detector_open(True)
    sp.spins["band_px"].setValue(90)                      # a setting changed, nothing re-detected with it
    start = {i: dict(v.profiles) for i, v in enumerate(s.videos)}
    sp.go(4)
    sp.apply_edit(line(4, lift=25.0))
    idle(win)
    assert s.get_profile(0, 5) == [(x, y + 1.0) for x, y in line(4, lift=25.0)] and s.videos[0].pinned == {4}
    after_first = dict(s.videos[0].profiles)
    sp.go(9)
    sp.apply_edit([(x, y - 10.0) for x, y in s.get_profile(0, 9)])
    idle(win)
    assert s.videos[0].pinned == {4, 9} and len(sp.undo_stack) == 2
    sp.go(0)
    fake_track.calls.clear()
    QTest.keyClick(sp.canvas, Qt.Key_Z, Qt.ControlModifier)          # Edit → Undo
    assert not sp.busy and fake_track.calls == []                    # restored, not re-detected
    assert s.videos[0].pinned == {4} and s.videos[0].profiles == after_first and (sp.cur, sp.k) == (0, 9)
    win.undo_act.trigger()
    assert not sp.busy and fake_track.calls == []
    assert s.videos[0].pinned == set() and s.videos[0].profiles == start[0] and sp.k == 4
    assert s.videos[1].profiles == start[1] and sp.canvas.line() == line(4)
    sp.undo()
    assert msgs[-1] == "Nothing to undo"
    # undoing a Clear, and a Reset to auto, puts the line / the pin back the same way
    sp.go(2)
    sp.clear_line()
    assert s.get_profile(0, 2) is None
    sp.undo()
    assert s.videos[0].profiles == start[0] and not sp.busy
    sp.apply_edit(line(2, lift=7.0))
    idle(win)
    pinned_state = dict(s.videos[0].profiles)
    sp.reset_auto()
    idle(win)
    assert s.videos[0].pinned == set() and s.get_profile(0, 2) != line(2, lift=7.0)
    fake_track.calls.clear()
    sp.undo()
    assert s.videos[0].pinned == {2} and s.videos[0].profiles == pinned_state and fake_track.calls == []
    # an undo while its own re-track is still running stops that job and leaves nothing half-tracked
    sp.undo()
    assert s.videos[0].profiles == start[0]
    fake_track.delay = 0.05
    sp.go(1)
    sp.apply_edit(line(1, lift=30.0))
    assert sp.busy
    sp.undo()
    fake_track.delay = 0.0
    idle(win)
    pump(50)
    assert s.videos[0].profiles == start[0] and not s.videos[0].pinned and not sp.busy
    win.ctrl.flush()
    assert Session.load(tmp_path / "s.session.json").videos[0].profiles == start[0]


@needs_videos
def test_keys_during_a_drag_do_nothing(win, tmp_path, fake_track):
    """B1: while a handle is held no key may change the frame or the video, and undo waits."""
    s = open_session(win, tmp_path, make_session(lines=True))
    s.remove_profile(1, 5)                                           # N would jump to the other video
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    c = sp.canvas
    sp.go(3)
    sp.apply_edit(line(3, lift=5.0))                                 # something to undo
    idle(win)
    sp.go(7)
    start = c.to_widget(QPointF(720.0, 347.0)).toPoint()
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, start)
    assert c.dragging
    for key, mod in ((Qt.Key_Right, Qt.NoModifier), (Qt.Key_Left, Qt.ShiftModifier), (Qt.Key_Home, Qt.NoModifier),
                     (Qt.Key_N, Qt.NoModifier), (Qt.Key_Space, Qt.NoModifier), (Qt.Key_Delete, Qt.NoModifier),
                     (Qt.Key_Z, Qt.ControlModifier)):
        QTest.keyClick(c, key, mod)
        QTest.mouseMove(c, start + QPoint(0, -10))                   # a move after each key (IndexError before)
        assert (sp.cur, sp.k) == (0, 7) and c.dragging and not sp.playing
    win.undo_act.trigger()
    assert s.videos[0].pinned == {3} and len(sp.undo_stack) == 1     # the undo did not run
    end = start + QPoint(0, -24)
    QTest.mouseMove(c, end)
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, end)
    idle(win)
    q = c.to_image(QPointF(end))
    assert s.videos[0].pinned == {3, 7} and not s.videos[1].pinned
    assert s.get_profile(0, 7)[1] == (round(q.x(), 2), round(q.y(), 2)) and len(s.get_profile(0, 7)) == 3
    # the release commits to the frame the gesture began on, whatever is shown by then
    sp.go(2)
    sp.apply_edit(line(9, lift=12.0), key=(s.videos[0].path, 9))
    idle(win)
    assert s.get_profile(0, 9) == line(9, lift=12.0) and 9 in s.videos[0].pinned and 2 not in s.videos[0].pinned
    assert sp.k == 2 and c.line() == s.get_profile(0, 2)


@needs_videos
def test_job_error_is_shown_and_not_retried(win, tmp_path, fake_track):
    """B5: a job that raised is dropped (the next edit does not run it again) and its error stays visible."""
    s = open_session(win, tmp_path, make_session())
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    fake_track.crash.add(4)
    sp.detect(all_videos=True)
    idle(win)
    assert not sp.busy and sp._todo == {} and not s.is_segmented(0) and not s.videos[1].profiles
    assert sp.job_error == "Detection stopped: RuntimeError: decoder gave up at frame 4."
    assert not sp.error_lbl.isHidden() and "decoder gave up" in sp.error_lbl.text()
    fake_track.crash.clear()
    fake_track.calls.clear()
    sp.load(1)
    sp.go(0)
    sp.canvas.points = []
    sp.apply_edit(line(0))                                           # an unrelated edit in the other video
    idle(win)
    assert fake_track.calls == [(list(range(1, L)), line(0))]        # only its own stretch: video 0 is not re-run
    assert sp.job_error == "" and sp.error_lbl.isHidden() and not s.is_segmented(0) and s.is_segmented(1)


@needs_videos
def test_running_job_and_fresh_edit_survive_a_session_switch(win, tmp_path, fake_track, monkeypatch):
    """B6: lines that landed from a running job are on disk when another session replaces this one, and
    reopening the open file right after an edit does not load the stale file over it."""
    monkeypatch.setattr(segment_page, "CHUNK", 3)
    s = open_session(win, tmp_path, make_session())
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    fake_track.delay = 0.05
    sp.detect()
    wait_until(lambda: 5 in s.videos[0].profiles, 20, "first lines")
    assert sp.busy
    win.new_session("surface")
    fake_track.delay = 0.0
    assert not sp.busy
    on_disk = Session.load(tmp_path / "s.session.json")
    assert {0, 1, 2, 3, 4, 5} <= set(on_disk.videos[0].profiles)
    # reopen, edit, reopen at once (well inside the deferred-save second)
    assert win.open_session(tmp_path / "s.session.json")
    wait_until(lambda: win.current_page().stage == Stage.SEGMENT, 30, "resume")
    settle(win, sp.canvas)
    s = win.ctrl.session
    sp.load(0)
    sp.go(1)
    sp.apply_edit(line(1, lift=33.0))
    assert win.open_session(tmp_path / "s.session.json")
    settle(win)
    fake_track.delay = 0.0
    assert win.ctrl.session.videos[0].pinned == {1} and win.ctrl.session.get_profile(0, 1) == line(1, lift=33.0)


@needs_videos
def test_lost_frames_cancel_and_settings(win, tmp_path, fake_track):
    s = open_session(win, tmp_path, make_session())
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    fake_track.fail.update({6, 7})
    sp.detect()
    idle(win)
    assert s.is_segmented(0) and s.get_profile(0, 7) == s.get_profile(0, 5)      # carried forward
    assert sp.lost[s.videos[0].path] == {6, 7} and sp.track.lost == {6, 7}
    assert msgs[-1].startswith("000_cropped.mp4: tracking lost on 2 frames (first: slice 7)")
    sp.go(6)
    assert sp.canvas.badge.startswith("Tracking lost") and sp.track.describe(6).endswith("previous frame's line)")
    sp.apply_edit(line(6, lift=5.0))                                              # correcting one clears its mark
    idle(win)
    assert 6 not in sp.lost[s.videos[0].path]
    # detector settings: stored on the session, used by the next job
    sp.set_detector_open(True)
    sp.spins["band_px"].setValue(64)
    sp.spins["min_contrast"].setValue(20)
    assert (s.skin.band_px, s.skin.min_contrast) == (64.0, 20.0)
    win.ctrl.flush()
    assert Session.load(tmp_path / "s.session.json").skin.band_px == 64.0
    # user cancel: nothing else runs, the job row goes away, no exception
    sp.detect(all_videos=True)
    sp.cancel_job()
    idle(win)
    assert not sp.job_row.isVisible() and not sp.busy


@needs_videos
def test_edit_during_a_running_job_restarts_it(win, tmp_path, fake_track, monkeypatch):
    monkeypatch.setattr(segment_page, "CHUNK", 3)                     # lines arrive 3 frames at a time
    s = open_session(win, tmp_path, make_session())
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    fake_track.delay = 0.05                                           # video 0 takes 0.6 s
    saves = []
    win.ctrl.saved.connect(saves.append)
    sp.detect(all_videos=True)
    wait_until(lambda: 5 in s.videos[0].profiles, 20, "first lines")
    assert sp.busy and not s.is_segmented(0)
    assert sp.track.lined >= {0, 1, 2} and sp.job_bar.value() > 0     # shown while the job runs
    sp.go(2)
    edited = line(2, lift=40.0)
    sp.apply_edit(edited)                                             # cancels and restarts with the new pin
    assert sp.busy
    fake_track.delay = 0.0
    idle(win)
    assert s.videos[0].pinned == {2} and s.get_profile(0, 2) == edited
    assert s.get_profile(0, 1) == [(x, y + 1.0) for x, y in line(0)]  # frames before the pin: tracked from 0
    assert all(s.get_profile(0, k) == [(x, y + (k - 2)) for x, y in edited] for k in range(3, L))   # seeded by it
    assert s.is_segmented(0) and s.is_segmented(1) and s.get_profile(1, 4) == [(x, y + 4.0) for x, y in line(0)]
    assert len(saves) <= 3                                            # per job / per second, never per frame
    saved = Session.load(tmp_path / "s.session.json")
    assert saved.videos[0].pinned == {2} and saved.is_segmented(1)


@needs_videos
def test_navigation_playback_and_cone(win, tmp_path, fake_track):
    s = open_session(win, tmp_path, make_session(lines=True, complete=True))
    s.volume.aperture_mm = 100.0
    win.ctrl.commit("volume")
    sp = win.pages[Stage.SEGMENT]
    win.goto(Stage.SEGMENT)
    settle(win, sp.canvas)
    c = sp.canvas
    QTest.keyClick(c, Qt.Key_Right)
    QTest.keyClick(c, Qt.Key_Right, Qt.ShiftModifier)
    assert sp.k == 11 and c.line() == line(11) and "slice 12/12" in c.caption and "frame 21" in c.caption
    QTest.keyClick(c, Qt.Key_Home)
    assert sp.k == 0
    QTest.keyClick(c, Qt.Key_End)
    assert sp.k == L - 1
    sp.track.frameClicked.emit(3)
    assert sp.k == 3
    sp.load(1)                                           # the other video keeps the slice index
    assert (sp.cur, sp.k) == (1, 3) and "20°" in c.caption and sp.table.currentRow() == 1
    sp.go(99)
    assert sp.k == L - 1
    # the cone: rim rays at asin(100 / 284) either side of the axis through the origin
    assert c.beam is not None and c.beam.origin == ORIGIN
    assert c.beam.alpha_deg == pytest.approx(np.degrees(np.arcsin(100 / 284)))
    assert c.beam.radius_px == pytest.approx(142.0 / MM)
    sp.cone_chk.setChecked(False)
    assert c.beam is None
    sp.cone_chk.setChecked(True)
    # Space plays to the last frame with the line overlaid, handles hidden
    sp.go(0)
    QTest.keyClick(c, Qt.Key_Space)
    assert sp.playing and not c.show_handles
    wait_until(lambda: not sp.playing, 20, "playback to end")
    assert sp.k == L - 1 and c.show_handles and c.line() == line(L - 1)
    QTest.keyClick(c, Qt.Key_Space)
    assert sp.playing
    click_at(c, 720.0, 600.0)                            # a press during playback only pauses
    assert not sp.playing and not s.videos[1].pinned


@needs_videos
def test_sync_changes_ask_about_hand_edited_lines(win, tmp_path, answers, fake_track):
    s = open_session(win, tmp_path, make_session(lines=True))
    sp = win.pages[Stage.SEGMENT]
    settle(win, sp.canvas)
    sp.go(4)
    sp.apply_edit(line(4, lift=9.0))
    idle(win)
    kept = dict(s.videos[0].profiles)
    win.goto(Stage.START)
    st = win.pages[Stage.START]
    st.load(0)
    st.seek(12)
    answers.queue.append(False)
    st.mark()
    assert s.videos[0].start == 10 and s.videos[0].profiles == kept
    title, text, yes, _ = answers.log[-1]
    assert "1 hand-edited skin line will be discarded" in text and yes == "Move start and discard 1 line"
    answers.queue.append(True)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    st.mark()
    assert s.videos[0].start == 12 and not s.videos[0].profiles and not s.videos[0].pinned
    # video 0's 12 lines, and video 1's last one: L shrank to 11 (video 1's breath is now the longest)
    assert s.common_length() == L - 1 and L - 1 not in s.videos[1].profiles
    assert msgs[-1].startswith(f"{L + 1} skin lines of the old frames dropped")
    st.undo()                                              # the mark's undo brings the lines back
    assert s.videos[0].start == 10 and s.videos[0].profiles == kept and s.videos[0].pinned == {4}
    assert s.common_length() == L and s.videos[1].profiles[L - 1] == line(L - 1)
    # removing a video with a hand-edited line
    win.goto(Stage.IMPORT)
    imp = win.pages[Stage.IMPORT]
    imp.table.selectRow(0)
    answers.queue.append(False)
    imp._remove_selected()
    assert "1 hand-edited skin line will be discarded" in answers.log[-1][1] and len(s.videos) == 2


# -- Origin -----------------------------------------------------------------------------------------
@needs_videos
def test_origin_click_drag_fields(win, tmp_path):
    base = make_session(lines=True, stage=Stage.ORIGIN)
    base.scale.p1, base.scale.p2, base.scale.mm = DEMO_SCALE[0], DEMO_SCALE[1], 100.0
    s = open_session(win, tmp_path, base)
    op = win.pages[Stage.ORIGIN]
    settle(win, op.canvas)
    c = op.canvas
    msgs = []
    win.ctrl.message.connect(msgs.append)
    assert op.cur == 0 and s.origin is None and not win.ctrl.stage_status()[Stage.ORIGIN][1]
    assert "every video" in op.instruction() and not op.col.isEnabled()
    x, y = click_at(c, 700.0, 590.0)
    assert s.origin == (round(x, 1), round(y, 1)) and win.ctrl.stage_status()[Stage.ORIGIN][1]
    assert op.col.value() == s.origin[0] and op.row.value() == s.origin[1]
    first = s.origin
    click_at(c, 300.0, 300.0)                              # a stray click never moves it
    assert s.origin == first and msgs[-1].startswith("The origin is set")
    x2, y2 = press_drag(c, first, (722.0, 600.0))
    assert s.origin == (round(x2, 1), round(y2, 1)) and s.origin != first
    op.col.setValue(722.0)
    op.row.setValue(600.0)
    assert s.origin == ORIGIN and (c.p1.x(), c.p1.y()) == ORIGIN
    # depth below the skin on the axis: line(0) passes (720, 340) -> (1040, 350)
    y_line = 340.0 + 10.0 * (722.0 - 720.0) / 320.0
    assert op.skin_depth_mm() == pytest.approx((600.0 - y_line) * MM)
    assert op.depth_lbl.text() == f"{(600.0 - y_line) * MM:.1f} mm below skin"
    op.set_slice(5)                                         # line(5) is 5 px deeper
    assert op.k == 5 and op.skin_depth_mm() == pytest.approx((600.0 - y_line - 5.0) * MM)
    # one origin for every video
    op.load(1)
    assert op.cur == 1 and (c.p1.x(), c.p1.y()) == ORIGIN and "20°" in c.caption
    assert c.beam.radius_px == pytest.approx(142.0 / MM) and c.beam.alpha_deg is None      # no aperture yet
    assert c.skin == s.videos[1].profiles[5]
    op.show_array()
    assert c.to_widget(QPointF(722.0, 600.0 - 142.0 / MM)).y() > c.view_rect().top()       # the arc's apex is in view
    assert Session.load(tmp_path / "s.session.json").origin == ORIGIN
    op.clear()
    assert s.origin is None and c.p1 is None and op.depth_lbl.text() == "— mm below skin"


# -- Volume -----------------------------------------------------------------------------------------
EVEN = (0.0, 60.0, 120.0)       # skin lines every 60 deg: no azimuth-gap warning


@needs_videos
def test_volume_settings_build_and_views(win, tmp_path):
    s = open_session(win, tmp_path, make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME, angles=EVEN))
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    r = vp.result
    msgs = []
    win.ctrl.message.connect(msgs.append)
    assert r is not None and r.length == L and list(r.frames) == list(range(L))
    # default settings: auto half-width = the measured skin radius, no ray check
    rad = (722.0 - 400.0) * MM                               # the lines reach 322 px left, 318 px right ...
    assert r.half_width_mm == pytest.approx(min(rad, (1040.0 - 722.0) * MM))
    assert vp.spin["half_width_mm"].text() == f"auto ({r.half_width_mm:.1f} mm)"
    assert vp.spin["aperture_mm"].text() == "none (no ray check)" and r.aperture_mm is None
    assert not vp.blocking() and vp.export_btn.isEnabled()
    rows = {text: ok for ok, text, _kind, _href in vp.checklist()}
    assert rows[f"Synced slice: L = {L} frames"] is True
    assert rows["Skin line on every frame of 3 videos (0 hand-edited)"] is True
    assert rows["Origin at column 722.0, row 600.0 px"] and rows["Image-right is +x at 0°, +y at 90°"]
    assert rows["Skin lines every ≤ 60° in azimuth"] is True                       # A4: always shown
    assert any(t.startswith("Ray check off") and ok is None for t, ok in rows.items())
    # settings round-trip into the session and the next build
    vp.set_volume(c_above_m_s=1500.0, c_below_m_s=1580.0, voxel_mm=2.0, half_width_mm=30.0, below_mm=10.0,
                  aperture_mm=80.0)
    v = s.volume
    assert (v.c_above_m_s, v.c_below_m_s, v.voxel_mm, v.half_width_mm, v.depth_mm, v.below_mm, v.aperture_mm) == \
        (1500.0, 1580.0, 2.0, 30.0, 142.0, 10.0, 80.0)
    assert vp.building
    wait_built(win)
    r = vp.result
    assert r.shape == (31, 31, 77)                           # 2 ceil(30 / 2) + 1; round(142 / 2) + round(10 / 2) + 1
    assert (r.c_above_m_s, r.c_below_m_s, r.aperture_mm) == (1500.0, 1580.0, 80.0)
    # A7: the Tensor line gives the grid's real extents (voxel centres), not only the shape
    assert vp.size_lbl.text() == ("Tensor 31 × 31 × 77 voxels (x, y, z): x, y ±30 mm, z -142 to 10 mm (voxel centres) · "
                                  "0.3 MB per step · 12 time steps (0.1 MB of height maps)")
    assert vp.spin["depth_mm"].toolTip().startswith("Extent above the origin = the array's radius of curvature")
    win.ctrl.flush()
    assert Session.load(tmp_path / "s.session.json").volume == v
    assert r.coverage_ok.all()
    assert any(t.startswith("Beam cone inside the measured skin on all 12 time steps") for t in
               (row[1] for row in vp.checklist()))
    # the three views show the current step; the time slider and Space step through the breath
    assert vp.map.scene is not None and vp.map.scene.frame == 0
    assert "image-right end" in vp.map.NOTE and "seen from the array" in vp.map.NOTE          # A6
    vp.set_step(7)
    assert vp.map.scene.frame == 7 and vp.time.value() == 7 and "step   8/12" in vp.time_lbl.text()
    assert vp.step_lbl.text().endswith(f"ray-check margin {vp.coverage(7).margin_mm:+.1f} mm")
    np.testing.assert_array_equal(vp.map.scene.height, r.height_mm[7])
    vp.tabs.setCurrentIndex(1)
    vp.set_plane(1)
    ss, zz, meas = vp.section.profile()
    assert vp.section.scene.frame == 7 and vp.az_lbl.text() == "60° · the 60° video's image plane"
    assert vp.az.value() == 60 and vp.section.ends() == ("image-left", "image-right")
    # along the 60 deg video's own plane the cut is that video's line: line(7) at r mm from the axis
    px = 722.0 + ss / MM
    want = (np.interp(px, [400.0, 720.0, 1040.0], [337.0, 347.0, 357.0]) - 600.0) * MM
    np.testing.assert_allclose(zz, want, atol=0.15)
    vp.az.setValue(75)                                       # off any video's plane: captioned with the azimuth
    assert vp.az_lbl.text() == "75°" and vp.section.ends() == ("azimuth 255°", "azimuth 75°") and vp.az.maximum() == 359
    vp.tabs.setCurrentIndex(2)
    assert vp.view3d.scene.frame == 7 and max(vp.view3d.mesh_shape()) <= MESH_CELLS + 2
    vp.view3d.grab()
    QTest.keyClick(vp.view3d, Qt.Key_Space)
    wait_until(lambda: vp.t != 7, 10, "playback")
    QTest.keyClick(vp.view3d, Qt.Key_Space)
    assert not vp._play.isActive()
    # B8 (optional part): the two speeds are scalars of the result; changing one rebuilds nothing
    r0 = vp.result
    vp.set_volume(c_above_m_s=1482.0)
    assert not vp.building and vp.result is r0 and r0.c_above_m_s == 1482.0 and s.volume.c_above_m_s == 1482.0
    assert surface.volume(r0, 0)[0, 0, 0] == np.float32(1482.0) and vp.scene(0).c_above == 1482.0
    # a radius below half the aperture is not accepted: the aperture follows, and the user is told (A7)
    vp.set_volume(depth_mm=30.0)
    assert s.volume.aperture_mm == pytest.approx(59.9) and not s.problems()
    assert msgs[-1].startswith("Aperture reduced from 80 to 59.9 mm")
    wait_built(win)
    assert vp.result.depth_mm == 30.0 and vp.result is not r0


@needs_videos
def test_volume_warnings_and_blocking(win, tmp_path, answers):
    base = make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME)
    for k in range(base.data_length(1)):                      # video 1's skin 20 px = 3.6 mm deeper on the axis
        base.set_profile(1, k, [(x, y + 20.0) for x, y in line(k)])
    base.remove_profile(2, 3)
    base.volume.aperture_mm = 270.0                           # rim rays almost horizontal: far outside the skin
    base.volume.half_width_mm = 90.0
    s = open_session(win, tmp_path, base)
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    r = vp.result
    assert s.problems() == ["040_cropped.mp4: 1 frames without a skin line"]
    assert vp.blocking()[0][1] == Stage.SEGMENT and not vp.export_btn.isEnabled()
    assert "Export blocked" in vp.block_lbl.text() and "stage:segment" in vp.block_lbl.text()
    assert not vp.export_to(tmp_path / "blocked.npz") and not (tmp_path / "blocked.npz").exists()
    texts = [t for t, _ in vp.warnings()]
    assert texts[0].startswith(f"Ray check fails on {L} of {L} time steps: the beam cone meets the skin outside")
    # A5: only the real causes. 270 mm on a 142 mm sphere puts the rim at z = -44 mm, below video 1's skin
    assert "axis not covered" not in texts[0] and "skin above the array rim (12 steps" in texts[0]
    assert any(t.startswith("Videos disagree about the skin height on the axis by up to 3.6 mm") for t in texts)
    assert any(t.startswith("1 time step use fewer than 3 videos (fewest: 2)") for t in texts)
    # A4: videos at 0, 20, 40 deg leave 140 deg between the 40 deg line and the far side of the 0 deg one, and
    # 160 deg on slice 4, where the 40 deg video has no line
    assert ("Skin lines every ≤ 160° in azimuth: the surface between them is interpolated across 160° (slice 4)"
            in texts)
    assert any(row[1].startswith("Half-width 90.0 mm is wider than the measured skin (56.8 mm)")
               for row in vp.checklist())
    assert not r.coverage_ok.any() and vp.map.scene.ring_outside().any()
    cov = vp.coverage(vp.t)
    assert vp.step_lbl.text().endswith(f"ray check ✕ cone {-cov.margin_mm:.1f} mm outside the measured skin, "
                                       "skin above the array rim")
    # the warnings ask first
    answers.queue.append(False)
    assert not vp.confirm_export() and "Ray check fails" in answers.log[-1][1]
    # links: a failing row jumps to its frame or its stage
    gone = []
    vp.gotoStage.connect(gone.append)
    vp._link("frame:9")
    assert vp.t == 9
    vp._link("stage:segment")
    assert gone == [Stage.SEGMENT] and win.current_page().stage == Stage.SEGMENT
    win.goto(Stage.VOLUME)
    # clearing the origin: nothing to show, and the checklist says why
    s.set_origin(None)
    win.ctrl.commit("origin")
    wait_built(win)
    assert vp.result is None and vp.map.scene is None and "origin not set" in vp.map.message
    assert (Stage.ORIGIN in [st for _, st in vp.blocking()]) and not vp.export_btn.isEnabled()


@needs_videos
def test_ray_check_names_its_cause_and_the_box(win, tmp_path):
    """A2 / A5: cone outside the tensor box although the ray check passes; hole on the axis; skin above the rim."""
    base = make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME, angles=EVEN)
    base.volume.aperture_mm = 100.0
    base.volume.half_width_mm = 10.0
    s = open_session(win, tmp_path, base)
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    r = vp.result
    assert r.coverage_ok.all() and r.cone_outside_box.all() and r.box_half_mm == 10.5
    w = int(np.argmax(r.coverage_reach_mm))
    need = int(np.ceil(r.coverage_reach_mm[w]))
    assert 15 < need < 22                          # skin ~46 mm above the origin, rim half-angle 20.6 deg
    text = (f"The beam cone meets the skin up to {need} mm off-axis but the box only reaches ±10.5 mm (slice "
            f"{w + 1}): enter a lateral half-width of at least {need} mm")
    assert text in [t for t, _ in vp.warnings()] and text + "." in vp.export_caveats()
    assert (False, text, "warn", f"frame:{w}") in vp.checklist()
    assert vp.map.ring_leaves_box() and "partly OUTSIDE this box" in vp.map.caption()
    vp.set_volume(half_width_mm=float(need))
    wait_built(win)
    assert not vp.result.cone_outside_box.any() and not vp.warnings()
    assert not vp.map.ring_leaves_box() and vp.map.caption().startswith("ring: beam cone meets the skin · ")
    # the skin above the array rim: a small sphere with a wide aperture (rim at z = -40 cos(asin(30 / 40)) = -26 mm)
    vp.set_volume(depth_mm=40.0, aperture_mm=60.0)
    wait_built(win)
    assert vp.result.coverage_rim_in_tissue.all()
    t0 = vp.warnings()[0][0]
    assert t0.startswith(f"Ray check fails on {L} of {L} time steps: ") and "skin above the array rim" in t0
    assert "skin above the array rim" in vp.step_lbl.text() and "margin" not in vp.step_lbl.text()
    # no skin line reaches the axis: the reason is the hole, and no margin is shown next to the cross
    for i in range(3):
        for k in range(L):
            s.set_profile(i, k, [(800.0, 340.0 + k), (1040.0, 350.0 + k)])
    win.ctrl.commit("profiles")
    vp.set_volume(depth_mm=142.0, aperture_mm=100.0, half_width_mm=None)
    wait_built(win)
    r = vp.result
    hole = (800.0 - 722.0) * MM
    assert not r.coverage_ok.any() and r.coverage_hole_mm == pytest.approx(hole) and (r.coverage_margin_mm > 0).all()
    t0 = vp.warnings()[0][0]
    assert f"axis not covered: no skin line within {hole:.1f} mm of it" in t0 and "worst" not in t0
    assert vp.step_lbl.text().endswith(f"ray check ✕ axis not covered (no skin line within {hole:.1f} mm)")
    assert any(t.startswith("Skin lines every ≤ 240° in azimuth") for t, _ in vp.warnings())      # one-sided lines


@needs_videos
@pytest.mark.parametrize("x_positive,flip_y", [("right", False), ("left", False), ("right", True), ("left", True)])
def test_section_along_a_video_plane_is_that_video_left_to_right(win, tmp_path, x_positive, flip_y):
    """A3: on a video's image plane the plot's right side is that video's image-right, for every orientation
    setting and for angles >= 180 and non-integer ones. Tilted analytic skin z = f(x, y) in mm."""
    f = lambda x, y: -50.0 - 0.30 * np.asarray(x, float) - 0.17 * np.asarray(y, float)
    angles = (0.0, 40.5, 250.0)
    xs = -1.0 if x_positive == "left" else 1.0

    def axis(theta):
        t = np.radians(theta)
        return np.cos(t), (-1.0 if flip_y else 1.0) * np.sin(t)

    def spec_line(i, k):                              # px = ox + x_sign r / m, py = oy + f(r a) / m
        ax, ay = axis(angles[i])
        r = np.linspace(-55.0, 55.0, 23)
        return list(zip((722.0 + xs * r / MM).tolist(), (600.0 + f(r * ax, r * ay) / MM).tolist()))
    base = make_session(n=3, lines=spec_line, complete=True, stage=Stage.VOLUME, angles=angles)
    base.x_positive, base.flip_y = x_positive, flip_y
    s = open_session(win, tmp_path, base)
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    vp.tabs.setCurrentIndex(1)
    for i, v in enumerate(s.videos):
        pts = v.profiles[0]
        image_right_shallower = pts[-1][1] < pts[0][1]            # smaller row = shallower, at the larger column
        vp.set_plane(i)
        ax, ay = axis(angles[i])
        az = np.degrees(np.arctan2(xs * ay, xs * ax)) % 360.0     # image-right = x_sign a
        assert vp.section_az == pytest.approx(az) and vp.plane_video == i
        assert vp.az_lbl.text() == f"{vp.section_az:g}° · the {angles[i]:g}° video's image plane"
        assert vp.section.ends() == ("image-left", "image-right")
        ss, zz, _ = vp.section.profile()
        assert (zz[-1] < zz[0]) == image_right_shallower, (angles[i], x_positive, flip_y)
        inside = np.abs(ss) <= 30.0
        np.testing.assert_allclose(zz[inside], f(ss * xs * ax, ss * xs * ay)[inside], atol=0.6)
        # the height map's label for this video sits on the same (image-right) side
        laz, label = vp.scene(0).spokes[i]
        assert label == f"{angles[i]:g}°" and laz == pytest.approx(az)
    # the slider lands on a whole-degree image-right azimuth: recognised as that video's plane
    whole = round(vp.az_plane.itemData(0))
    vp.az.setValue((whole + 7) % 360)
    assert vp.plane_video is None
    vp.az.setValue(whole % 360)
    assert vp.plane_video == 0


def test_3d_view_has_the_height_maps_handedness(app):
    """A1: the 3D view is the height map's scene, not its mirror image. Seen from the array side, +y is
    counter-clockwise from +x on screen in both; the 3D top view is the height map."""
    from pigmotion.gui.surfaceviews import HeightMapView, Scene, Surface3D, surface_basis
    x = np.arange(-40.0, 41.0)
    X, Y = np.meshgrid(x, x, indexing="ij")
    h = (-55.0 - 0.3 * Y).astype(np.float32)                      # shallower toward +y only
    sc = Scene(x_mm=x, y_mm=x, height=h, measured=np.ones(h.shape, bool), z_range=(-67.0, -43.0), depth_mm=142.0,
               below_mm=0.0, c_above=1480.0, c_below=1540.0, aperture_mm=100.0)
    m, v = HeightMapView(), Surface3D()
    for w in (m, v):
        w.resize(520, 440)
        w.set_scene(sc)
    O, PX, PY = (0.0, 0.0, -55.0), (30.0, 0.0, -55.0), (0.0, 30.0, -64.0)      # on the skin

    def turn(o, a, b):                                # z of (a - o) x (b - o) in screen coordinates (y down)
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    mo, mx, my = (m.to_screen(p[0], p[1]) for p in (O, PX, PY))
    mo, mx, my = ((q.x(), q.y()) for q in (mo, mx, my))
    assert mx[0] > mo[0] and abs(mx[1] - mo[1]) < 1e-6 and my[1] < mo[1] and abs(my[0] - mo[0]) < 1e-6   # +x right, +y up
    assert turn(mo, mx, my) < 0                       # counter-clockwise on a screen whose y runs down
    v.set_view(0.0, 89.9)                             # straight down from the array
    (o, a, b), _ = v.project(np.array([O, PX, PY]))
    assert a[0] > o[0] + 20 and abs(a[1] - o[1]) < 1.0 and b[1] < o[1] - 20 and abs(b[0] - o[0]) < 1.0
    for az, el in ((30.0, 24.0), (-140.0, 60.0), (95.0, 5.0), (200.0, 80.0)):       # any view from the array side
        v.set_view(az, el)
        (o, a, b), _ = v.project(np.array([O, PX, PY]))
        assert turn(o, a, b) < 0, (az, el)
        B = surface_basis(az, el)
        np.testing.assert_allclose(B @ B.T, np.eye(3), atol=1e-12)                 # a rigid view of the scene
        assert B[2][2] < 0 and B[1][2] < 0            # viewer on the z < 0 side; deeper is down on screen
    v.set_view(30.0, -24.0)                           # from inside the tissue the same scene is seen from behind
    (o, a, b), _ = v.project(np.array([O, PX, PY]))
    assert turn(o, a, b) > 0
    v.reset_view()
    assert v.el > 0
    v.grab()
    m.grab()


@needs_videos
def test_oversize_build_is_refused(win, tmp_path, monkeypatch):
    """B8: the height maps' size is estimated first; too large is not built and blocks the export."""
    monkeypatch.setattr(volume_page, "MAX_MAP_BYTES", 2e5)
    s = open_session(win, tmp_path, make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME, angles=EVEN))
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    est = volume_page.estimate_size(s)
    assert (est["T"], est["nx"], est["ny"], est["nz"]) == (L, 115, 115, 143)            # 2 ceil(56.8) + 1
    assert est["maps_bytes"] == L * 115 * 115 * 5 and est["tensor_bytes"] == 115 * 115 * 143 * 4
    assert vp.result is None and vp.too_big and not vp.export_btn.isEnabled()
    why = "0.8 MB of height maps (12 time steps × 115 × 115): increase the voxel size or reduce the half-width"
    assert (why, None) in vp.blocking() and (False, why, "bad", "") in vp.checklist()
    assert why in vp.block_lbl.text() and why in vp.map.message
    assert vp.size_lbl.text().startswith("Tensor 115 × 115 × 143 voxels · 7.6 MB per step · 12 time steps: 0.8 MB "
                                         "of height maps, not built")
    assert not vp.export_to(tmp_path / "x.npz")
    vp.set_volume(voxel_mm=4.0)                       # 31 x 31 per step: fits
    wait_built(win)
    assert vp.result is not None and not vp.too_big and vp.result.shape[:2] == (31, 31) and vp.export_btn.isEnabled()
    assert not vp.blocking()


@needs_videos
def test_export_writes_npz_json_and_tensors(win, tmp_path, answers, monkeypatch):
    s = open_session(win, tmp_path, make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME, angles=EVEN))
    vp = win.pages[Stage.VOLUME]
    vp.set_volume(voxel_mm=2.0, aperture_mm=80.0)
    wait_built(win)
    assert vp.export_caveats() == []
    vp.tensor_chk.setChecked(True)
    vp.tensor_which.setCurrentIndex(vp.tensor_which.findData("every"))
    vp.every.setValue(5)
    assert vp.tensor_frames() == [0, 5, 10]
    nx, ny, nz = vp.result.shape
    assert vp.tensor_lbl.text().startswith(f"3 files × {nx * ny * nz * 4 / 1e6:.1f} MB")
    assert export_surface(win, tmp_path / "no_such_folder" / "surf.npz") is None      # reported, not raised
    assert vp.export_lbl.text().startswith("Export failed: FileNotFoundError") and not vp.exporting
    out = export_surface(win, tmp_path / "surf.npz", tensors="every", every=5)
    npz, js, files = out
    assert npz == tmp_path / "surf.npz" and js.name == "surf.json"
    assert [f.name for f in files] == ["sound_speed_0000.npy", "sound_speed_0005.npy", "sound_speed_0010.npy"]
    assert files[0].parent.name == "surf_tensors" and "3 tensors in surf_tensors/" in vp.export_lbl.text()
    back = surface.load_surface(npz)
    assert list(back.frames) == list(range(L)) and back.shape == (nx, ny, nz)
    assert (back.c_above_m_s, back.c_below_m_s, back.voxel_mm, back.aperture_mm) == (1480.0, 1540.0, 2.0, 80.0)
    np.testing.assert_array_equal(back.height_mm, vp.result.height_mm)
    vol = surface.volume(npz, 5)
    assert vol.dtype == np.float32 and set(np.unique(vol)) == {np.float32(1480.0), np.float32(1540.0)}
    np.testing.assert_array_equal(np.load(files[1]), vol)
    # origin voxel is tissue, the top of the column on the axis is water
    ix = iy = nx // 2
    iz0 = int(np.flatnonzero(back.z_mm == 0)[0])
    assert vol[ix, iy, iz0] == 1540.0 and vol[ix, iy, 0] == 1480.0
    meta = json.loads(js.read_text())
    assert meta["npz"] == "surf.npz" and meta["qa"]["time_steps"] == L
    assert Session.from_dict(meta["session"]).workflow == "surface"
    # B3: exporting again over the same name says both files are replaced, and asks about the old tensors
    tdir = tmp_path / "surf_tensors"
    (tdir / "notes.txt").write_text("mine")
    vp.set_step(7)
    answers.queue += [True, True]
    out = export_surface(win, tmp_path / "surf.npz", tensors="current")
    (t1, x1, y1, _), (t2, x2, y2, n2) = answers.log[-2:]
    assert t1 == "Replace the existing export?" and "surf.npz and surf.json already exist" in x1 and y1 == "Overwrite"
    assert t2 == "Replace the tensor files?" and "holds 3 tensor files from an earlier export" in x2
    assert (y2, n2) == ("Replace 3 files", "Skip the tensors")
    assert sorted(q.name for q in tdir.iterdir()) == ["notes.txt", "sound_speed_0007.npy"]     # only its own files
    assert [f.name for f in out[2]] == ["sound_speed_0007.npy"]
    answers.queue += [True, False]                           # overwrite, but keep the old tensors: none written
    out = export_surface(win, tmp_path / "surf.npz", tensors="every", every=5)
    assert out[2] == [] and sorted(q.name for q in tdir.iterdir()) == ["notes.txt", "sound_speed_0007.npy"]
    assert "tensor" not in vp.export_lbl.text()
    answers.queue.append(False)                              # declining the overwrite exports nothing
    stamp = npz.stat().st_mtime_ns
    assert not vp.export_to(tmp_path / "surf.npz") and npz.stat().st_mtime_ns == stamp
    # no tensors
    out = export_surface(win, tmp_path / "plain.npz")
    assert out[2] == [] and not (tmp_path / "plain_tensors").exists() and (tmp_path / "plain.json").exists()
    # a large tensor set asks first
    monkeypatch.setattr(volume_page, "CONFIRM_BYTES", 1000.0)
    answers.queue.append(False)
    assert not vp.export_to(tmp_path / "big.npz", tensors="all") and not (tmp_path / "big.npz").exists()
    assert answers.log[-1][0] == "Write the tensors?" and f"{L} tensors" in answers.log[-1][1]
    answers.queue.append(True)
    out = export_surface(win, tmp_path / "big.npz", tensors="all")
    assert len(out[2]) == L and s.problems() == []


@needs_videos
def test_export_is_stopped_cleanly_by_close_or_session_switch(win, tmp_path, answers, monkeypatch):
    """B7: closing during a tensor export asks; a stopped export leaves no partial tensor set behind and
    reports nothing into the next session."""
    real = surface.write_tensors

    def slow(*a, **k):
        time.sleep(0.15)                                     # 12 tensors take ~1.8 s
        return real(*a, **k)
    monkeypatch.setattr(surface, "write_tensors", slow)
    open_session(win, tmp_path, make_session(n=3, lines=True, complete=True, stage=Stage.VOLUME, angles=EVEN))
    vp = win.pages[Stage.VOLUME]
    vp.set_volume(voxel_mm=4.0)
    wait_built(win)
    msgs = []
    win.ctrl.message.connect(msgs.append)
    assert vp.export_to(tmp_path / "a.npz", tensors="all")
    wait_until(lambda: len(list((tmp_path / "a_tensors").glob("*.npy"))) >= 2, 20, "first tensors")
    answers.queue.append(False)                              # "Keep exporting"
    win.close()
    assert win.isVisible() and vp.exporting and answers.log[-1][0] == "Stop the export?"
    win.new_session("surface")                               # the session goes away under the export
    assert not vp.exporting and vp.export_lbl.text() == ""
    wait_until(lambda: not vp.exporter.running(), 20, "export thread")
    pump(30)
    assert not (tmp_path / "a_tensors").exists() and (tmp_path / "a.npz").exists()      # no partial folder
    assert msgs[-1].startswith("Export stopped: another session was opened") and vp.last_export is None
    # the Cancel button keeps what is written and says the folder is incomplete
    assert win.open_session(tmp_path / "s.session.json")
    wait_until(lambda: win.current_page().stage == Stage.VOLUME, 30, "resume")
    wait_built(win)
    assert vp.export_to(tmp_path / "b.npz", tensors="all")
    wait_until(lambda: len(list((tmp_path / "b_tensors").glob("*.npy"))) >= 2, 20, "first tensors")
    vp.cancel_export()
    wait_until(lambda: not vp.exporting, 20, "cancel")
    n = len(list((tmp_path / "b_tensors").glob("*.npy")))
    assert 2 <= n < L and f"cancelled after {n} of {L} tensors: the folder is incomplete" in vp.export_lbl.text()
    # closing for real: asked, then stopped and cleaned up
    assert vp.export_to(tmp_path / "c.npz", tensors="all")
    wait_until(lambda: len(list((tmp_path / "c_tensors").glob("*.npy"))) >= 2, 20, "first tensors")
    answers.queue.append(True)
    win.close()
    assert not win.isVisible() and not vp.exporter.running()
    assert not (tmp_path / "c_tensors").exists() and (tmp_path / "c.json").exists()
