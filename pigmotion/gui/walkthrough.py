"""Drive a MainWindow through every stage programmatically (screenshots script and GUI tests).

Uses the pages' real methods (seek/mark/place/...), only bypassing mouse events.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from ..session import Stage

# Plausible picks for the 9 example videos (frame indices); purely synthetic.
DEMO_STARTS = [14, 31, 6, 47, 22, 39, 11, 27, 18]
DEMO_RUN = [118, 124, 112, 130, 121, 116, 127, 119, 125]   # end = start + run
DEMO_HALF_SLICE_PX = 12.0   # feature visible while its out-of-plane offset is within this (demo only)


def pump(ms: int = 0) -> None:
    end = time.monotonic() + ms / 1000
    while True:
        QApplication.processEvents()
        if time.monotonic() >= end:
            return
        time.sleep(0.005)


def wait_until(cond, timeout: float = 30.0, what: str = "condition") -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError(f"timed out waiting for {what}")
        QApplication.processEvents()
        time.sleep(0.005)


def settle(win, view=None, timeout: float = 15.0) -> None:
    """Wait for video loading, frame decodes and a sharp frame in `view`."""
    wait_until(lambda: not win.ctrl.pool.busy(), timeout, "videos to open")
    wait_until(win.ctrl.frames.idle, timeout, "decoder idle")
    click = win.pages.get(Stage.CLICK)
    if click is not None:
        wait_until(click.fusion_idle, timeout, "live fusion")
    if view is not None:
        wait_until(lambda: not view.low_res, timeout, "sharp frame")
    pump(30)


def _path(k: int, L: int) -> tuple[float, float, float]:
    ph = 2 * math.pi * k / max(L - 1, 1)
    return 28 * math.sin(ph), 14 * (1 - math.cos(ph)), 46 * math.sin(ph / 2)


def synthetic_visible(k: int, L: int, angle_deg: float, half_slice: float = DEMO_HALF_SLICE_PX) -> bool:
    """The demo feature is in video i's image plane while its out-of-plane offset is <= half_slice;
    videos far from the motion direction lose it for longer. Always visible at k = 0."""
    x, y, _ = _path(k, L)
    t = math.radians(angle_deg)
    return abs(-math.sin(t) * x + math.cos(t) * y) <= half_slice


def synthetic_click(i: int, k: int, L: int, angle_deg: float, rng: np.random.Generator,
                    noise_px: float = 1.2) -> tuple[float, float]:
    """Project a smooth 3D breathing path into video i (image-right = +lateral)."""
    x, y, z = _path(k, L)
    t = math.radians(angle_deg)
    u = math.cos(t) * x + math.sin(t) * y
    cx, cy = 690 + 9 * i, 560 + 6 * i
    return cx + u + rng.normal(0, noise_px), cy + z + rng.normal(0, noise_px)


def mark_starts(win, which: list[int], starts=DEMO_STARTS) -> None:
    page = win.pages[Stage.START]
    for i in which:
        page.load(i)
        page.seek(starts[i])
        page.mark()


def mark_ends(win, which: list[int], starts=DEMO_STARTS, runs=DEMO_RUN) -> None:
    page = win.pages[Stage.END]
    for i in which:
        page.load(i)
        src = win.ctrl.source(i)
        page.seek(min(starts[i] + runs[i], src.frame_count - 1))
        page.mark()


def click_videos(win, which: list[int], seed: int = 0, partial: int | None = None, noise_px: float = 1.2,
                 hide: bool = False) -> None:
    """Label the required frames of the given videos in the Click page's own order (grid first, then
    the frames around visibility changes); `partial` stops after that many labels per video.
    hide: frames where synthetic_visible is False get "not visible" (X) instead of a click."""
    page = win.pages[Stage.CLICK]
    s = win.ctrl.session
    L = s.common_length()
    rng = np.random.default_rng(seed)
    for i in which:
        last, n = -1, 0
        while partial is None or n < partial:
            k = s.next_missing(i, last)
            if k is None:
                break
            page.go(page.seq.index((i, k)))
            if hide and not synthetic_visible(k, L, s.videos[i].angle_deg):
                page.hide_current()
            else:
                page.place(QPointF(*synthetic_click(i, k, L, s.videos[i].angle_deg, rng, noise_px)))
            last, n = k, n + 1


def synthetic_width_px(angle_deg: float) -> float:
    """Demo feature: an ellipse in x-y, 52 px across along 30 deg, 30 px across it."""
    t = math.radians(angle_deg - 30.0)
    return 1 / math.hypot(math.cos(t) / 52, math.sin(t) / 30)


def measure_widths(win, which: list[int]) -> None:
    """Two edge clicks per video on the Width page, centred on that video's k=0 synthetic click."""
    page = win.pages[Stage.WIDTH]
    s = win.ctrl.session
    for i in which:
        page.load(i)
        cx, cy = synthetic_click(i, 0, 2, s.videos[i].angle_deg, np.random.default_rng(0), 0.0)
        w = synthetic_width_px(s.videos[i].angle_deg)
        page.set_points((round(cx - w / 2, 1), cy - 2), (round(cx + w / 2, 1), cy + 3))


def export_csv(win, path: str | Path):
    page = win.pages[Stage.EXPORT]
    win.goto(Stage.EXPORT)
    return page.export_to(str(path))


# -- surface workflow ---------------------------------------------------------------------------------
DEMO_ORIGIN = (722.0, 600.0)                 # px: sector centre column, ~48 mm below the skin
DEMO_SCALE = ((1427.0, 147.0), (1427.0, 707.0), 10.0, "cm")   # the example videos' 0 and 10 cm ticks
DEMO_APERTURE_MM = 100.0


def detect_skin(win, all_videos: bool = True, timeout: float = 240.0) -> None:
    """Run the Segment page's detection job (current video or all) and wait for it."""
    page = win.pages[Stage.SEGMENT]
    page.detect(all_videos=all_videos)
    wait_until(lambda: not page.busy, timeout, "skin detection")


def edit_skin_line(win, i: int, k: int, dy: float = 12.0) -> list[tuple[float, float]]:
    """Hand edit: move the middle handle of video i's line at slice k by dy px (pins the frame, re-tracks
    the frames it seeds) and wait for the re-track. Returns the stored line."""
    page = win.pages[Stage.SEGMENT]
    page.load(i)
    page.go(k)
    pts = win.ctrl.session.get_profile(i, k)
    j = len(pts) // 2
    pts[j] = (pts[j][0], pts[j][1] + dy)
    page.apply_edit(pts)
    wait_until(lambda: not page.busy, 120.0, "re-tracking")
    return win.ctrl.session.get_profile(i, k)


def label_orientation(win, right_0: str = "+x", right_90: str = "+y") -> None:
    """Answer both Orientation questions so that image-right is right_0 at 0° and right_90 at 90°."""
    op, s = win.pages[Stage.ORIENT], win.ctrl.session
    op.set_right_0(right_0)
    pi = s.perpendicular_video_index()
    if pi is not None:
        up = math.sin(math.radians(s.videos[pi].angle_deg)) > 0
        op.set_right_perp(right_90 if up else ("-" if right_90[0] == "+" else "+") + right_90[1])


def setup_surface(win, origin=DEMO_ORIGIN, scale=DEMO_SCALE, x_positive: str = "right",
                  aperture_mm: float | None = DEMO_APERTURE_MM) -> None:
    """Origin, orientation, scale and the aperture through their pages."""
    win.goto(Stage.ORIGIN)
    win.pages[Stage.ORIGIN].set_origin(*origin)
    win.goto(Stage.ORIENT)
    label_orientation(win, *(("+x", "+y") if x_positive == "right" else ("-x", "-y")))
    win.goto(Stage.SCALE)
    win.pages[Stage.SCALE].set_points(*scale)
    win.goto(Stage.VOLUME)
    win.pages[Stage.VOLUME].set_volume(aperture_mm=aperture_mm)
    wait_built(win)


def wait_built(win, timeout: float = 120.0) -> None:
    page = win.pages[Stage.VOLUME]
    wait_until(lambda: not page.building, timeout, "surface build")
    pump(20)


def export_surface(win, path: str | Path, tensors: str | None = None, every: int | None = None):
    """(npz, json, [tensor files]) written by the Volume page, or None if the export is blocked."""
    page = win.pages[Stage.VOLUME]
    win.goto(Stage.VOLUME)
    wait_built(win)
    if not page.export_to(str(path), tensors=tensors, every=every):
        return None
    wait_until(lambda: not page.exporting, 300.0, "surface export")
    return page.last_export
