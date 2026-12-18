"""Drive the real app through every stage and save PNGs in both themes to docs/screenshots/.

    QT_QPA_PLATFORM=offscreen ~/.venvs/pigMotion/bin/python scripts/screenshots.py [--size 1280x800]
        [--only motion|surface]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pigmotion.gui import theme  # noqa: E402
from pigmotion.gui.app import create_app  # noqa: E402
from pigmotion.gui.walkthrough import (DEMO_STARTS, click_videos, detect_skin, edit_skin_line,  # noqa: E402
                                       export_csv, export_surface, label_orientation, mark_ends, mark_starts, measure_widths, pump,
                                       settle, setup_surface, wait_built, wait_until)
from pigmotion.session import Stage  # noqa: E402


def clone(src: str, dst: Path) -> str:
    """Copy-on-write clone on APFS (instant), plain copy elsewhere. Sessions resolve symlinks, so no links."""
    if subprocess.run(["cp", "-c", src, str(dst)], capture_output=True).returncode != 0:
        shutil.copy2(src, dst)
    return str(dst)


def motion_shots(win, shot, tmp: Path, paths: list[str]) -> None:
    shot("00_empty")
    win.ctrl.new_session(paths, spacing_deg=20.0, path=tmp / "shots.session.json")
    settle(win)
    shot("01_import")

    # -- sync start ---------------------------------------------------------
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    shot("02a_sync_first", sp.view)
    mark_starts(win, [0, 1, 2, 3])
    sp.seek(DEMO_STARTS[4] + 3)
    shot("02b_sync_4of9", sp.view)
    mark_starts(win, list(range(4, 9)))
    sp.load(3)
    shot("02c_sync_all", sp.view)

    # -- end: crop variant, then pick variant ---------------------------------
    win.goto(Stage.END)
    ep = win.pages[Stage.END]
    shot("03a_end_crop", ep.view)
    ep._choice_changed("pick")
    mark_ends(win, [0, 1, 2, 3, 4])
    shot("03b_end_pick_5of9", ep.view)
    mark_ends(win, list(range(5, 9)))
    shot("03c_end_pick_all", ep.view)
    ep.load(2)                                   # shortest breath: plays on to the longest (outlined)
    ep.seek(DEMO_STARTS[2] + win.ctrl.session.common_length() - 4)
    shot("03d_end_longest_crop", ep.view)

    # -- click ----------------------------------------------------------------
    s = win.ctrl.session
    s.set_stride(4)
    win.ctrl.commit("stride")
    win.goto(Stage.CLICK)
    cp = win.pages[Stage.CLICK]
    click_videos(win, [0], partial=12, hide=True)
    cp.canvas.mouse_img = QPointF(760, 520)
    shot("04a_click_first_video", cp.canvas)
    click_videos(win, [0, 1, 2], seed=1, hide=True)
    click_videos(win, [3], seed=2, partial=7, hide=True)
    cp.canvas.mouse_img = QPointF(720, 600)

    def zoom():
        cp.canvas.fit_view()
        cp.canvas.set_view(cp.canvas.fit_scale() * 2.2, QPointF(720, 600))
    shot("04b_click_3_done", cp.canvas, prep=lambda: cp.canvas.fit_view())
    shot("04c_click_zoomed", cp.canvas, prep=zoom)
    cp.canvas.fit_view()
    # a frame marked "not visible" in a finished video
    hi, hk = next((i, min(s.videos[i].hidden)) for i in (2, 1, 0) if s.videos[i].hidden)
    cp.go(cp.seq.index((hi, hk)))
    cp.canvas.mouse_img = QPointF(720, 600)
    shot("04e_click_hidden", cp.canvas)
    # second pass: video 6's grid labelled, the frames around its visibility changes still to do
    click_videos(win, [6], seed=4, partial=len(s.grid_indices(6)), hide=True)
    cp.jump_video(6)
    assert cp.pass_text(6).startswith("Second pass"), cp.pass_text(6)
    shot("04f_click_second_pass", cp.canvas)
    # hold-to-track mid-run on video 4 (rate 2 fps so the run is still going while both themes are shot)
    cp.jump_video(4)
    settle(win, cp.canvas)
    cp.rate.setValue(2)
    c = cp.canvas
    # starts on video 4's synthetic frame-0 point (walkthrough.synthetic_click), so its loop still closes
    track = [c.to_widget(QPointF(726 + 3 * j, 584 + 4 * j)).toPoint() for j in range(4)]
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, track[0])
    wait_until(lambda: cp.run is not None, 5, "hold to start")
    for q in track[1:3]:
        QTest.mouseMove(c, q)
        n = len(cp.run["before"])
        wait_until(lambda: len(cp.run["before"]) > n, 5, "hold tick")
    QTest.mouseMove(c, track[3])
    shot("04d_click_hold_tracking", c)
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, track[3])
    cp.rate.setValue(5)
    win.goto(Stage.EXPORT)
    shot("07a_results_before_orientation")
    win.goto(Stage.CLICK)

    # -- orientation ----------------------------------------------------------
    win.goto(Stage.ORIENT)
    op = win.pages[Stage.ORIENT]
    shot("05a_orient_unset", op.canvas)
    label_orientation(win)
    shot("05b_orient_set", op.canvas)

    # -- scale ------------------------------------------------------------------
    win.goto(Stage.SCALE)
    sc = win.pages[Stage.SCALE]
    sc.set_points((1427.0, 147.0), (1427.0, 707.0), 10.0, "cm")
    sc.canvas.mouse_img = QPointF(1427, 650)
    shot("06_scale", sc.canvas)
    sc.canvas.mouse_img = None

    # -- feature width (optional) -----------------------------------------------------------
    win.goto(Stage.WIDTH)
    wp = win.pages[Stage.WIDTH]
    measure_widths(win, list(range(7)))
    wp.load(3)
    wp.canvas.fit_view()
    wp.canvas.set_view(wp.canvas.fit_scale() * 2.0, QPointF(720, 560))
    wp.canvas.mouse_img = QPointF(735, 640)                 # loupe sits left of the cursor, below the bracket
    shot("06b_width", wp.canvas)
    wp.canvas.mouse_img = None
    wp.canvas.fit_view()

    # -- finish clicks and results ---------------------------------------------
    win.goto(Stage.CLICK)
    click_videos(win, list(range(3, 9)), seed=3, hide=True)
    win.goto(Stage.EXPORT)
    shot("07_results")
    rp = win.pages[Stage.EXPORT]
    rp.tabs.setCurrentIndex(1)
    rp.view3d.planes.setChecked(True)
    rp.table.selectRow(min(48, rp.result.length - 1))
    shot("07b_results_3d")
    rp.tabs.setCurrentIndex(0)
    rp.view3d.planes.setChecked(False)
    csv, js = export_csv(win, tmp / "trajectory.csv")
    rows = csv.read_text().strip().splitlines()
    print(f"exported {csv} ({len(rows) - 1} rows x {len(rows[0].split(','))} cols)")
    main_session = win.ctrl.path

    # -- long file names ------------------------------------------------------------------
    long_dir = tmp / "long"
    long_dir.mkdir()
    stem = "pig3_site3_transcostal_pre_respiratory_gating_rotational_sweep_LOGIQ_C1-6_2025-02-26_take2_final"
    longp = [clone(paths[i], long_dir / f"{20 * i:03d}_{stem}.mp4") for i in range(3)]
    win.ctrl.new_session(longp, spacing_deg=20.0, path=tmp / ("long_" + "x" * 50 + ".session.json"))
    settle(win)
    win.goto(Stage.IMPORT)
    shot("08a_long_names_import")
    win.goto(Stage.START)
    mark_starts(win, [0, 1])
    shot("08b_long_names_sync", win.pages[Stage.START].view)
    mark_starts(win, [2])
    win.goto(Stage.END)
    win.goto(Stage.CLICK)
    shot("08c_long_names_click", win.pages[Stage.CLICK].canvas)

    # -- 18 videos at 10° ------------------------------------------------------------------
    d18 = tmp / "v18"
    d18.mkdir()
    p18 = [clone(paths[j % 9], d18 / f"{10 * j:03d}_cropped.mp4") for j in range(18)]
    win.ctrl.new_session(p18, spacing_deg=10.0, path=tmp / "v18.session.json")
    settle(win)
    starts18 = [DEMO_STARTS[j % 9] for j in range(18)]
    win.goto(Stage.START)
    sp = win.pages[Stage.START]
    mark_starts(win, list(range(7)), starts18)
    shot("09a_18_sync_7of18", sp.view)
    mark_starts(win, list(range(7, 18)), starts18)
    sp.load(9)
    shot("09b_18_sync_all", sp.view)
    win.goto(Stage.END)
    win.ctrl.session.set_stride(4)
    win.ctrl.commit("stride")
    win.goto(Stage.CLICK)
    click_videos(win, [0, 1, 2, 3], seed=5)
    shot("09c_18_click", win.pages[Stage.CLICK].canvas)
    win.goto(Stage.ORIENT)
    label_orientation(win, "-x", "-y")
    win.pages[Stage.ORIENT]._flip(True)
    shot("09d_18_orient_flipped", win.pages[Stage.ORIENT].canvas)

    # -- minimum window size 1024x680 ---------------------------------------------------------
    win.open_session(main_session)
    settle(win)
    win.resize(1024, 680)
    pump(100)
    for st, name, view in ((Stage.IMPORT, "10a_small_import", None), (Stage.START, "10b_small_sync", "view"),
                           (Stage.END, "10c_small_end", "view"), (Stage.CLICK, "10d_small_click", "canvas"),
                           (Stage.ORIENT, "10e_small_orient", "canvas"), (Stage.SCALE, "10f_small_scale", "canvas"),
                           (Stage.WIDTH, "10f2_small_width", "canvas"), (Stage.EXPORT, "10g_small_results", None)):
        win.goto(st)
        pg = win.pages[st]
        shot(name, getattr(pg, view) if view else None)


def surface_shots(win, shot, tmp: Path, paths: list[str], W: int, H: int) -> None:
    """The surface workflow on the example videos: real detection, one hand edit, synthetic origin/scale."""
    win.resize(W, H)
    pump(100)
    win.ctrl.new_session(paths, spacing_deg=20.0, path=tmp / "surface.session.json", workflow="surface")
    settle(win)
    win.goto(Stage.IMPORT)
    shot("11a_surface_import")
    win.goto(Stage.START)
    mark_starts(win, list(range(len(paths))))
    win.goto(Stage.END)
    win.pages[Stage.END]._choice_changed("pick")
    mark_ends(win, list(range(len(paths))))
    win.goto(Stage.SEGMENT)
    sp = win.pages[Stage.SEGMENT]
    shot("11b_segment_empty", sp.canvas)
    detect_skin(win, all_videos=True)
    sp.load(0)
    sp.go(40)
    shot("11c_segment_detected", sp.canvas)
    edit_skin_line(win, 0, 40, dy=-10.0)
    setup_surface(win)                               # origin, +x, scale, aperture: the cone shows on Segment
    win.goto(Stage.SEGMENT)
    sp.load(0)
    sp.go(40)
    sp.canvas.sel = len(sp.canvas.points) // 2
    sp.set_detector_open(True)

    def zoom():
        sp.canvas.fit_view()
        sp.canvas.set_view(sp.canvas.fit_scale() * 2.0, QPointF(722, 420))
    shot("11d_segment_edited", sp.canvas, prep=lambda: sp.canvas.fit_view())
    shot("11e_segment_zoomed", sp.canvas, prep=zoom)
    sp.canvas.fit_view()
    sp.set_detector_open(False)
    win.goto(Stage.ORIGIN)
    op = win.pages[Stage.ORIGIN]
    op.canvas.mouse_img = QPointF(770, 560)
    shot("12a_origin", op.canvas)
    op.canvas.mouse_img = None
    shot("12b_origin_array", op.canvas, prep=op.show_array)
    op.canvas.fit_view()
    op.load(4)                                       # the same pixel in another view
    shot("12c_origin_other_video", op.canvas)
    win.goto(Stage.VOLUME)
    vp = win.pages[Stage.VOLUME]
    wait_built(win)
    vp.set_step(30)
    shot("13a_volume_height_map")
    vp.tabs.setCurrentIndex(1)
    vp.az.setValue(40)
    shot("13b_volume_cross_section")
    vp.tabs.setCurrentIndex(2)
    shot("13c_volume_3d")
    vp.set_volume(half_width_mm=80.0, aperture_mm=230.0)   # wider than the measured skin: warnings
    wait_built(win)
    vp.tabs.setCurrentIndex(0)
    shot("13d_volume_warnings")
    vp.tabs.setCurrentIndex(2)
    shot("13e_volume_warnings_3d")
    vp.set_volume(half_width_mm=None, aperture_mm=100.0)
    wait_built(win)
    vp.tabs.setCurrentIndex(0)
    npz, js, files = export_surface(win, tmp / "surface.npz", tensors="every", every=40)
    print(f"exported {npz} ({npz.stat().st_size / 1e6:.1f} MB) + {len(files)} tensors")
    shot("13f_volume_exported")
    # minimum window size
    win.resize(1024, 680)
    pump(100)
    for st, name, view in ((Stage.SEGMENT, "14a_small_segment", "canvas"), (Stage.ORIGIN, "14b_small_origin", "canvas"),
                           (Stage.VOLUME, "14c_small_volume", None)):
        win.goto(st)
        shot(name, getattr(win.pages[st], view) if view else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    ap.add_argument("--only", choices=("all", "motion", "surface"), default="all",
                    help="motion: the 00-10 series; surface: the 11-14 series")
    args = ap.parse_args()
    W, H = map(int, args.size.split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pigmotion-shots-"))
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp))   # keep user prefs untouched
    app = create_app(org="pigmotion-screenshots")
    from pigmotion.gui.mainwindow import MainWindow
    win = MainWindow()
    win.resize(W, H)
    win.show()
    pump(50)

    def shot(name: str, view=None, prep=None) -> None:
        for mode in ("light", "dark"):
            theme.manager().set_mode(mode)
            if prep:
                prep()
            settle(win, view)
            win.grab().save(str(out / f"{name}_{mode}.png"))
        print("saved", name)

    paths = sorted(str(p) for p in (ROOT / "angular_videos").glob("*.mp4"))
    if args.only in ("all", "motion"):
        motion_shots(win, shot, tmp, paths)
    if args.only in ("all", "surface"):
        surface_shots(win, shot, tmp, paths, W, H)
    win.close()
    print("screenshots in", out)


if __name__ == "__main__":
    main()
