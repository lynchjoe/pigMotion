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
    if view is not None:
        wait_until(lambda: not view.low_res, timeout, "sharp frame")
    pump(30)


def synthetic_click(i: int, k: int, L: int, angle_deg: float, rng: np.random.Generator,
                    noise_px: float = 1.2) -> tuple[float, float]:
    """Project a smooth 3D breathing path into video i (image-right = +lateral)."""
    ph = 2 * math.pi * k / max(L - 1, 1)
    x, y, z = 28 * math.sin(ph), 14 * (1 - math.cos(ph)), 46 * math.sin(ph / 2)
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


def click_videos(win, which: list[int], seed: int = 0, partial: int | None = None, noise_px: float = 1.2) -> None:
    """Place synthetic clicks on every required frame of the given videos (first `partial` only if set)."""
    page = win.pages[Stage.CLICK]
    s = win.ctrl.session
    L = s.common_length()
    rng = np.random.default_rng(seed)
    for i in which:
        ks = s.required_indices()[: partial] if partial else s.required_indices()
        for k in ks:
            page.go(page.seq.index((i, k)))
            page.place(QPointF(*synthetic_click(i, k, L, s.videos[i].angle_deg, rng, noise_px)))


def export_csv(win, path: str | Path):
    page = win.pages[Stage.EXPORT]
    win.goto(Stage.EXPORT)
    return page.export_to(str(path))
