"""Fix round 5: gaps the round-4 scrutiny found (each test kills a named surviving mutant)."""
import json

import numpy as np
import pytest

from pigmotion.export import export
from pigmotion.fusion import SIGMA_RANGE, fuse, fuse_session
from pigmotion.session import Session, VideoEntry

ANG3 = [0.0, 60.0, 120.0]


def _loop(L=61):
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([10 * (1 - np.cos(ph)) / 2, 4 * np.sin(ph), 30 * (1 - np.cos(ph)) / 2])


def _project(p, ang=ANG3, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.radians(np.asarray(ang, float))
    a = np.stack([np.cos(t), np.sin(t)], -1)
    tr = np.empty((len(ang), len(p), 2))
    tr[..., 0] = 500 + a @ p[:, :2].T
    tr[..., 1] = 400 + p[None, :, 2]
    return tr + rng.normal(0, noise, tr.shape)


def _dispose(*ws):
    from PySide6.QtCore import QCoreApplication, QEvent
    for w in ws:
        w.close() if hasattr(w, "close") else None
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


# -- sigma clamp; z and x/y share lambda -------------------------------------------------------

def test_sigma_is_clamped_both_ways():
    p = _loop()
    r = fuse(_project(p, [0.0]), [0.0], smoothing=1e-9)                          # one view, exact, ~no smoothing
    assert r.sigma_measured and r.sigma_px == SIGMA_RANGE[0]                      # residual 0: floor
    r = fuse(_project(p, noise=60.0, seed=1), ANG3)
    assert r.sigma_measured and r.sigma_px == SIGMA_RANGE[1]                  # wild picks: ceiling


def test_z_uses_the_same_lambda_as_xy():
    rng = np.random.default_rng(2)
    L = 61
    sig = 5 * np.sin(np.linspace(0, 2 * np.pi, L)) + rng.normal(0, 1.0, L)
    sig -= sig[0]
    tr = np.zeros((1, L, 2))
    tr[0, :, 0] = 300 + sig
    tr[0, :, 1] = 200 + sig                                  # same signal laterally and in depth
    for s4 in (1e-5, 1e-3):
        r = fuse(tr, [0.0], smoothing=s4, mu=0.0)
        np.testing.assert_allclose(r.xyz_px[:, 0], r.xyz_px[:, 2], atol=1e-9)


# -- export metadata values ----------------------------------------------------------------------

def test_export_lambda_and_closure_gap_in_mm(tmp_path):
    L = 41
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=float(a), start=0, frame_count=L, fps=25.0)
                        for a in (0, 90)], stride=1, x_positive="right", smoothing=2e-4)
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 40), 10.0              # 0.25 mm/px
    p = _loop(L) + np.outer(np.clip(np.arange(L) - 30, 0, None) / 10, [8.0, 0.0, 4.0])   # ends off origin
    tr = _project(p, [0.0, 90.0])
    for i in range(2):
        for k in range(L):
            s.set_click(i, k, *tr[i, k])
    r = fuse_session(s)
    _, j = export(s, r, tmp_path / "m.csv")
    d = json.loads(j.read_text())
    assert d["fusion"]["lambda_per_frame"] == pytest.approx(2e-4 * 25.0 ** 4)
    assert d["fusion"]["smoothing_s4"] == 2e-4
    np.testing.assert_allclose(d["residuals"]["closure_gap_mm"], np.asarray(r.closure_gap_px) * 0.25)
    assert d["residuals"]["closure_gap_px"][0] > 5                             # it is the ~8 px x offset


# -- Results page: slider value <-> session value <-> label ---------------------------------------

def test_results_smoothing_slider_mapping_and_label(app):
    from pigmotion.gui.controller import SessionController
    from pigmotion.gui.pages.results_page import LOG_LAMBDA, ResultsPage
    L = 31
    s = Session(videos=[VideoEntry("/v/000.mp4", angle_deg=0.0, start=0, frame_count=L, fps=30.0)],
                stride=1, x_positive="right", smoothing=3e-4)
    for k in range(L):
        s.set_click(0, k, 100 + k, 50)
    ctrl = SessionController()
    ctrl.session = s
    rp = ResultsPage(ctrl)
    rp.show()                                                # refresh only runs while visible
    rp.enter()
    st = LOG_LAMBDA[2]
    assert rp.lam.value() == round(np.log10(3e-4) / st) and rp.lam_lbl.text() == "3e-4 s⁴"
    rp.lam.setValue(round(-2 / st))
    assert s.smoothing == pytest.approx(1e-2) and rp.lam_lbl.text() == "1e-2 s⁴"
    rp.lam.setValue(round(-5.5 / st))
    assert s.smoothing == pytest.approx(10 ** -5.5) and rp.lam_lbl.text() == "3.2e-6 s⁴"
    rp.slice.setValue(7.5)
    assert s.slice_mm == 7.5
    rp._refuse.timeout.emit()
    assert rp.result.smoothing == pytest.approx(10 ** -5.5)
    _dispose(rp)
    ctrl.shutdown()


# -- 3D viewer: trail across the seam, speed ---------------------------------------------------------

def test_3d_trail_wraps_across_the_seam(app):
    from pigmotion.gui.view3d import TRAIL, Trajectory3D
    v = Trajectory3D()
    v.set_data(np.zeros((40, 3)))
    v.set_frame(2)
    tr = v.trail_frames()
    assert len(tr) == TRAIL and tr[-1] == (1, 1) and tr[-2] == (2, 0)
    assert tr[-3] == (3, 38) and tr[-4] == (4, 37)            # frame 39 is frame 0: skipped
    v.set_frame(25)
    assert [k for _, k in v.trail_frames()] == list(range(25 - TRAIL, 25))
    _dispose(v)


def test_3d_speed_sets_the_timer_interval(app):
    from pigmotion.gui.view3d import SPEEDS, Trajectory3DPanel
    p = Trajectory3DPanel()
    p.show()
    p.set_data(np.zeros((50, 3)), fps=20.0)
    p.toggle_play()
    got = {}
    for j, sp in enumerate(SPEEDS):
        p.speed.setCurrentIndex(j)
        got[sp] = p.timer.interval()
    assert got == {0.25: 200, 0.5: 100, 1.0: 50, 2.0: 25}
    p.stop()
    _dispose(p)


# -- the "not visible" badge is painted --------------------------------------------------------

@pytest.mark.parametrize("mode", ["light", "dark"])
def test_hidden_badge_pixels(app, mode):
    from PySide6.QtGui import QColor, QImage
    from pigmotion.gui import theme
    from pigmotion.gui.imageview import pill_rect
    from pigmotion.gui.pages.click_page import HIDDEN_BADGE, ClickCanvas
    theme.manager().set_mode(mode)
    c = ClickCanvas()
    c.resize(800, 640)
    img = QImage(800, 600, QImage.Format_RGB888)
    img.fill(QColor(0, 0, 0))
    c.set_image(img)
    c.show()
    v = c.view_rect()
    r = pill_rect(theme.ui_font(12, bold=True), HIDDEN_BADGE, v.left() + 12, v.top() + 10, h=24)
    want = QColor(theme.OVERLAY["hidden"])

    def lavender(on):
        c.hidden = on
        c.mouse_img = None
        g = c.grab().toImage()
        n = 0
        for x in range(int(r.left()), int(r.right()), 2):
            for y in range(int(r.top()), int(r.bottom()), 2):
                q = g.pixelColor(x, y)
                n += abs(q.red() - want.red()) + abs(q.green() - want.green()) + abs(q.blue() - want.blue()) < 90
        return n
    assert lavender(True) > 15 and lavender(False) == 0
    _dispose(c)
