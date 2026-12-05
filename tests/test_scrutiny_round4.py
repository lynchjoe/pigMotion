"""Scrutiny round 4: gaps found by mutation testing and an independent ground-truth simulation.

Tests marked "EXPOSES" fail on 9d270e9 by design: they pin behaviour the README promises but the code does not
deliver. Everything else pins behaviour that is correct today but that no existing test would notice breaking.
"""
import math

import numpy as np
import pytest

from pigmotion.export import export
from pigmotion.fusion import fuse, fuse_session
from pigmotion.session import HIDDEN, Session, VideoEntry

ANG9 = np.arange(0, 180, 20.0)


def loop(L=131, amp=(10.0, 5.0, 40.0)):
    """Closed breath (p[L-1] = p[0] = 0), so the open/closed fit question does not enter."""
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([amp[0] * (1 - np.cos(ph)) / 2, amp[1] * np.sin(ph), amp[2] * (1 - np.cos(ph)) / 2])


def project(p, ang=ANG9, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.radians(np.asarray(ang, float))
    a = np.stack([np.cos(t), np.sin(t)], -1)
    tr = np.empty((len(ang), len(p), 2))
    tr[..., 0] = 500 + a @ p[:, :2].T
    tr[..., 1] = 400 + p[None, :, 2]
    return tr + rng.normal(0, noise, tr.shape)


def gain(xyz, p):
    """Least-squares gain of fused vs truth per axis (insensitive to zero-mean noise)."""
    return (xyz * p).sum(0) / (p * p).sum(0)


def session_from(p, ang=ANG9, noise=0.0, seed=0):
    tr = project(p, ang, noise, seed)
    s = Session(videos=[VideoEntry(f"/v/{int(a):03d}.mp4", angle_deg=float(a), start=0, frame_count=len(p), fps=30.0)
                        for a in ang], stride=1, x_positive="right")
    for i in range(len(ang)):
        for k in range(len(p)):
            s.set_click(i, k, *tr[i, k])
    return s


# -- EXPOSES: the in-plane pull biases the default fit's lateral amplitude -------------------------
@pytest.mark.parametrize("sigma", [2.0, 3.0])
def test_EXPOSES_default_fit_lateral_amplitude_not_shrunk_when_all_views_see_it(sigma):
    """Every view sees the feature at every frame, data exact: the default fit should reproduce the breath.

    mu_i (n_i.p)^2 is applied for every visible view, so with V views spread over 180 deg it acts as a ridge
    penalty (V mu / 2)|p|^2 against data curvature (V / 2): x/y shrink by 1/(1 + mu). mu = (sigma/h)^2 with the
    default h = 14.6 px gives -1.9 % at sigma = 2 px and -4.1 % at 3 px; z is unaffected. README claims the
    default keeps amplitude within 2 %.
    """
    p = loop()
    r = fuse(project(p), ANG9, sigma_px=sigma)
    g = gain(r.xyz_px, p)
    assert g[2] == pytest.approx(1.0, abs=0.005)
    assert g[0] == pytest.approx(1.0, abs=0.02) and g[1] == pytest.approx(1.0, abs=0.02), g   # README: within 2 %


def test_EXPOSES_default_session_fit_noisy_picks_amplitude():
    """Same through the public session path with real pick noise (sigma measured, not given)."""
    p = loop()
    gs = [gain(fuse_session(session_from(p, noise=3.0, seed=sd)).xyz_px, p) for sd in range(8)]
    g = np.mean(gs, 0)
    assert g[2] == pytest.approx(1.0, abs=0.01)
    assert abs(g[0] - g[2]) < 0.02 and abs(g[1] - g[2]) < 0.02, g      # x/y and z scaled alike


# -- pins: mu formula, sigma refit, session settings reach the fit -------------------------------

def test_mu_is_sigma_over_h_squared_and_refit_uses_measured_sigma():
    p = loop()
    tr = project(p, noise=2.0, seed=1)
    for h in (10.0, 30.0):
        r = fuse(tr, ANG9, half_extent_px=h, sigma_px=2.5)
        np.testing.assert_allclose(r.mu, (2.5 / h) ** 2)
    r = fuse(tr, ANG9)
    assert r.sigma_measured
    np.testing.assert_allclose(r.mu, np.clip((r.sigma_px / r.half_extent_px) ** 2, 1e-4, 1.0))
    again = fuse(tr, ANG9, sigma_px=r.sigma_px)             # the final p is the fit with the measured sigma
    np.testing.assert_allclose(r.xyz_px, again.xyz_px, atol=1e-9)


def test_fuse_session_uses_session_smoothing_slice_and_width():
    p = loop(61)
    s = session_from(p, noise=1.0)
    tr = np.array([[s.videos[i].clicks[k] for k in range(61)] for i in range(9)], float)
    for sm, sl in ((1e-3, 3.0), (1e-5, 3.0), (1e-3, 12.0)):
        s.smoothing, s.slice_mm = sm, sl
        r = fuse_session(s)
        want = fuse(tr, ANG9, smoothing=sm, half_extent_px=[s.half_extent_px(i) for i in range(9)])
        np.testing.assert_allclose(r.xyz_px, want.xyz_px, atol=1e-9)
        assert r.smoothing == sm
    s.set_width(0, (0.0, 0.0), (80.0, 0.0))               # a measured width changes h, hence mu
    assert not np.allclose(fuse_session(s).half_extent_px, r.half_extent_px)


# -- pins: session clearing rules for hidden marks not covered elsewhere -----------------------------

def _hs():
    s = Session(videos=[VideoEntry(f"/v/{i}.mp4", angle_deg=20.0 * i, start=0, frame_count=20, fps=30.0)
                        for i in range(2)], stride=5)
    s.set_click(0, 0, 1, 1)
    s.set_hidden(0, 3)
    s.set_hidden(1, 4)
    return s


def test_clear_clicks_also_clears_hidden():
    s = _hs()
    assert s.clear_clicks(0) == 2 and s.videos[0].hidden == set()
    assert s.clear_clicks() == 1 and s.videos[1].hidden == set()


def test_set_video_info_clearing_start_clears_hidden_too():
    s = _hs()
    s.videos[0].start = 15
    assert s.set_video_info(0, 10, 30.0) == 2                # start 15 >= 10 frames: start and labels go
    assert s.videos[0].start is None and s.videos[0].hidden == set() and s.videos[0].clicks == {}


def test_remove_video_counts_hidden():
    s = _hs()
    assert s.remove_video(1) == 1


def test_second_pass_is_empty_until_the_grid_is_done():
    s = Session(videos=[VideoEntry("/v/0.mp4", start=0, frame_count=13, fps=30.0)], stride=4)
    s.set_click(0, 0, 1, 1)
    s.set_hidden(0, 4)                                        # 0c|4h: 1..3 required, but 8, 12 still missing
    assert s.missing_clicks(0) == [1, 2, 3, 8, 12] and s.second_pass(0) == []


def test_problems_bridged_counts_only_complete_videos():
    s = Session(videos=[VideoEntry(f"/v/{i}.mp4", angle_deg=90.0 * i, start=0, frame_count=5, fps=30.0)
                        for i in range(2)], stride=1, x_positive="right")
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 10), 1.0
    for k in range(5):
        s.set_click(0, k, k, 0) if k != 2 else s.set_hidden(0, 2)
    s.set_click(1, 0, 0, 0)
    s.set_click(1, 2, 0, 0)                                   # video 1 sees k=2 but is incomplete
    assert "frame 2: not seen in any fully labelled video (values are bridged)" in s.problems()


# -- pins: export metadata fields that no test distinguishes ---------------------------------------

def test_export_position_frames_data_length_and_mu(tmp_path):
    import json
    s = Session(videos=[VideoEntry("/v/000.mp4", angle_deg=0.0, start=0, frame_count=40, fps=30.0),
                        VideoEntry("/v/090.mp4", angle_deg=90.0, start=0, frame_count=30, fps=30.0)],
                use_end_frames=True, stride=4, x_positive="right")
    s.videos[0].end, s.videos[1].end = 20, 10                 # L = 21; video 1 has data for all 21
    s.set_video_info(1, 15, 30.0)                             # ... until its file is shorter: data_length 15
    for i in range(2):
        for k in s.required_indices(i):
            s.set_click(i, k, 100 + k, 50)
    r = fuse_session(s)
    _, j = export(s, r, tmp_path / "e.csv")
    d = json.loads(j.read_text())
    assert d["videos"][1]["data_length"] == 15 and d["common_length"] == 21
    assert d["videos"][0]["position_frames"] == 21 > len(s.videos[0].clicks)   # interpolated frames count
    np.testing.assert_allclose(d["fusion"]["mu"], r.mu)
    assert d["fusion"]["sigma_px"] == r.sigma_px


# -- GUI: the Results smoothing slider and slice thickness actually re-fuse ----------------------

def _results_page(app, s):
    from pigmotion.gui.controller import SessionController
    from pigmotion.gui.pages.results_page import ResultsPage
    ctrl = SessionController()                                # no path: nothing saved
    ctrl.session = s
    rp = ResultsPage(ctrl)
    rp.resize(1200, 800)
    rp.show()
    rp.enter()
    return ctrl, rp


def _dispose(ctrl, rp):
    from PySide6.QtCore import QCoreApplication, QEvent
    rp.close()
    rp.deleteLater()
    ctrl.shutdown()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_results_smoothing_slider_and_slice_refuse(app):
    from pigmotion.gui.walkthrough import wait_until
    s = session_from(loop(61), ANG9[:3], noise=2.0)
    ctrl, rp = _results_page(app, s)
    try:
        r0 = rp.result
        assert r0 is not None and r0.smoothing == pytest.approx(1e-3)
        rp.lam.setValue(round(-5.0 / 0.05))                   # slider at 1e-5 s^4
        assert s.smoothing == pytest.approx(1e-5)
        wait_until(lambda: rp.result is not r0, 3, "re-fuse after the slider")
        assert rp.result.smoothing == pytest.approx(1e-5)
        want = fuse_session(s).xyz_px
        np.testing.assert_allclose([rp.model.value(20, c) for c in (2, 3, 4)], want[20], atol=1e-4)  # table shows it
        r1 = rp.result
        rp.slice.setValue(12.0)
        wait_until(lambda: rp.result is not r1, 3, "re-fuse after the slice thickness")
        assert s.slice_mm == 12.0 and rp.result.half_extent_px[0] == pytest.approx(s.half_extent_px(0))
        assert rp.result.half_extent_px[0] > r1.half_extent_px[0]
    finally:
        _dispose(ctrl, rp)
