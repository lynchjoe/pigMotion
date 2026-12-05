"""The fused breath is a closed loop: p_{L-1} = p_0 = 0 with smoothness wrapping the seam (fusion.py)."""
import csv
import json

import numpy as np
import pytest

from pigmotion.export import export
from pigmotion.fusion import CLOSURE_WARN_MM, fuse, fuse_session
from pigmotion.session import Session, VideoEntry

ANG = [0.0, 60.0, 120.0]


def periodic(L=91):
    """Closes at k = L-1 with matching velocity (period L-1)."""
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([10 * (1 - np.cos(ph)), 3 * np.sin(ph), 15 * (1 - np.cos(ph))])


def displaced_end(L=91, D=(4.0, -2.0, 3.0), frac=0.3):
    """periodic() plus an offset that ramps in over the last `frac` of the breath and reaches D at L-1."""
    k = np.arange(L)
    ramp = np.clip((k - (1 - frac) * (L - 1)) / (frac * (L - 1)), 0, None)
    return periodic(L) + np.outer(ramp, D)


def project(xyz, angles=ANG, visible=None):
    t = np.radians(np.asarray(angles, float))
    a = np.stack([np.cos(t), np.sin(t)], axis=-1)
    tr = np.empty((len(angles), len(xyz), 2))
    tr[..., 0] = 500 + a @ xyz[:, :2].T
    tr[..., 1] = 400 + xyz[None, :, 2]
    if visible is not None:
        tr[~np.asarray(visible)] = np.nan
    return tr


def test_last_row_exactly_zero():
    for kw in ({}, dict(smoothing=0.0), dict(smoothing=1.0), dict(mu=0.0)):
        r = fuse(project(displaced_end()), ANG, **kw)
        assert (r.xyz_px[-1] == 0).all() and (r.xyz_px[0] == 0).all() and r.closed, kw


def test_periodic_path_has_no_extra_bias():
    xyz = periodic()
    for s4 in (1e-6, 1e-4):
        closed = np.abs(fuse(project(xyz), ANG, smoothing=s4, mu=0.0).xyz_px - xyz).max()
        opened = np.abs(fuse(project(xyz), ANG, smoothing=s4, mu=0.0, closed=False).xyz_px - xyz).max()
        assert closed <= opened + 1e-6                     # closing a truly periodic path costs nothing
        assert closed < 0.05 if s4 == 1e-6 else closed < 1.0


def test_displaced_end_closes_and_gap_reports_the_offset():
    D = np.array([4.0, -2.0, 3.0])
    xyz = displaced_end(D=D)
    r = fuse(project(xyz), ANG, smoothing=1e-5, mu=0.0)
    o = fuse(project(xyz), ANG, smoothing=1e-5, mu=0.0, closed=False)
    assert (r.xyz_px[-1] == 0).all()
    np.testing.assert_allclose(r.closure_gap_px, D, atol=0.1)                 # open spline rounds the ramp
    np.testing.assert_allclose(r.closure_gap_px, o.xyz_px[-1], atol=1e-9)    # = where the open fit ends
    assert r.closure_gap_norm_px == pytest.approx(np.linalg.norm(D), abs=0.1)
    change = np.linalg.norm(r.xyz_px - o.xyz_px, axis=1)
    L = len(xyz)
    assert change[L // 3] < 0.05 * change[L - 2]                             # absorbed near the seam
    np.testing.assert_allclose(r.last_offset_px[:, 1], D[2])                 # each video's own end offset
    np.testing.assert_allclose(r.last_offset_px[0, 0], D[0], atol=1e-9)      # 0 deg sees x


def test_velocity_joins_across_the_seam():
    # half-sine: closes in position but leaves frame 0 moving out and arrives moving in -> a corner
    L = 91
    h = np.sin(np.pi * np.arange(L) / (L - 1))
    xyz = np.column_stack([10 * h, 0 * h, 5 * h])

    def jump(p):                                    # velocity into L-1 vs out of 0 (frame L-1 == frame 0)
        return np.linalg.norm((p[-1] - p[-2]) - (p[1] - p[0]))
    for s4 in (1e-4, 1e-3):
        r = fuse(project(xyz), ANG, smoothing=s4, mu=0.0)
        o = fuse(project(xyz), ANG, smoothing=s4, mu=0.0, closed=False)
        assert jump(r.xyz_px) < 0.3 * jump(o.xyz_px), s4
    # the seam stencil (L-2, 0, 1) is no larger than its neighbours: no kink at the wrap
    p = r.xyz_px
    cyc = np.concatenate([p[-4:-1], p[:4]])          # L-4 .. L-2, 0 .. 3
    d2 = np.linalg.norm(np.diff(cyc, 2, axis=0), axis=1)
    assert d2[2] <= 1.2 * max(d2[1], d2[3])


def test_bridged_gap_spanning_the_seam():
    L = 61
    xyz = periodic(L)
    vis = np.ones((3, L), bool)
    vis[:, L - 6:] = False                          # nobody sees the end ...
    vis[:, 1:5] = False                             # ... nor the start after frame 0
    for s4 in (1e-4, 0.0):
        r = fuse(project(xyz, visible=vis), ANG, smoothing=s4)
        assert np.isfinite(r.xyz_px).all() and (r.xyz_px[-1] == 0).all()
        assert r.bridged_frames() == list(range(1, 5)) + list(range(L - 6, L - 1))   # L-1 is pinned
    r = fuse(project(xyz, visible=vis), ANG, smoothing=1e-4, mu=0.0)
    np.testing.assert_allclose(r.xyz_px[[2, L - 3]], xyz[[2, L - 3]], atol=0.6)  # carried smoothly through


def test_frame_rate_independent_closure():
    gaps, mids = [], []
    for fps, L in ((30.0, 91), (60.0, 181)):
        xyz = displaced_end(L)
        r = fuse(project(xyz), ANG, fps=fps, smoothing=1e-3, mu=0.0)
        gaps.append(r.closure_gap_px)
        mids.append(r.xyz_px[(L - 1) * 2 // 3])     # same instant in the breath
    np.testing.assert_allclose(gaps[0], gaps[1], atol=0.1)    # open-end extrapolation: O(1/fps) discretisation
    np.testing.assert_allclose(mids[0], mids[1], atol=0.005)


def test_lambda_zero_does_not_raise_and_still_closes():
    xyz = displaced_end()
    vis = np.ones((1, len(xyz)), bool)
    vis[0, 20:30] = False
    for kw in (dict(mu=0.0), {}):
        r = fuse(project(xyz, [0.0], visible=vis), [0.0], smoothing=0.0, **kw)
        assert np.isfinite(r.xyz_px).all() and (r.xyz_px[-1] == 0).all()
    r = fuse(project(xyz), ANG, smoothing=0.0, mu=0.0)
    np.testing.assert_allclose(r.xyz_px[:-1], xyz[:-1], atol=1e-9)           # per-frame LS elsewhere


def test_session_export_and_qa(tmp_path):
    L = 31
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=0, frame_count=L, fps=30.0)
                        for a in (0, 90)], stride=1, x_positive="right")
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 10), 2.0               # 0.2 mm/px
    xyz = displaced_end(L, D=(10.0, 0.0, 0.0))                                # 10 px = 2 mm > CLOSURE_WARN_MM
    tr = project(xyz, [0.0, 90.0])
    for i in range(2):
        for k in range(L):
            s.set_click(i, k, *tr[i, k])
    r = fuse_session(s)
    assert r.closure_warning() and r.closure_gap_norm_px * 0.2 > CLOSURE_WARN_MM
    np.testing.assert_allclose(r.last_offset_px[0], [10.0, xyz[-1, 2]], atol=1e-9)
    c, j = export(s, r, tmp_path / "c.csv")
    rows = list(csv.DictReader(c.open()))
    assert len(rows) == L and [rows[-1][k] for k in ("x_px", "y_px", "z_px", "x_mm")] == ["0", "0", "0", "0"]
    d = json.loads(j.read_text())["residuals"]
    assert d["closed"] and d["closure_warning"] and len(d["closure_gap_mm"]) == 3
    assert d["closure_gap_norm_px"] == pytest.approx(r.closure_gap_norm_px)
    assert d["last_frame_offset_px"][0][0] == pytest.approx(10.0)
    assert not fuse_session(s, closed=False).closed


def test_results_page_reports_closure(app):
    from PySide6.QtCore import QCoreApplication, QEvent
    from pigmotion.gui.controller import SessionController
    from pigmotion.gui.pages.results_page import ResultsPage
    ctrl = SessionController()                       # no path: nothing is saved
    rp = ResultsPage(ctrl)
    L = 31
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=0, frame_count=L, fps=30.0)
                        for a in (0, 90)], stride=1, x_positive="right")
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 10), 2.0
    ctrl.session = s
    for D, warn in (((10.0, 0.0, 0.0), True), ((0.5, 0.0, 0.0), False)):
        tr = project(displaced_end(L, D=D), [0.0, 90.0])
        for i in range(2):
            for k in range(L):
                s.set_click(i, k, *tr[i, k])
        rp.refresh("enter")
        txt = rp.check_lbl.text()
        assert "Loop closure gap" in rp.res_lbl.text()
        if warn:
            assert "Loop closure gap" in txt and "(over 1 mm)" in txt and "largest last-frame offset 0°" in txt
        else:
            assert "Breath closes: open fit would end" in txt and "mm) from the start" in txt
    rp.deleteLater()
    ctrl.shutdown()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
