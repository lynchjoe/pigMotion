"""Scrutiny round 4, loop closure: default-parameter closed fit against ground truth, seam distortion, QA.

Needs the closed-loop fit (fuse(..., closed=...)). Tests marked EXPOSES fail by design.
"""
import numpy as np
import pytest

from pigmotion.fusion import fuse

ANG9 = np.arange(0, 180, 20.0)
L = 131


def loop(amp=(15.0, 7.5, 60.0)):
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    return np.column_stack([amp[0] * (1 - np.cos(ph)) / 2, amp[1] * np.sin(ph), amp[2] * (1 - np.cos(ph)) / 2])


def ramp_end(D):
    """Offset ramping in over the last 30 % of the breath, reaching D at L-1: the breath does not close."""
    k = np.arange(L)
    return np.outer(np.clip((k - 0.7 * (L - 1)) / (0.3 * (L - 1)), 0, None), D)


def project(p, ang=ANG9, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.radians(np.asarray(ang, float))
    a = np.stack([np.cos(t), np.sin(t)], -1)
    tr = np.empty((len(ang), len(p), 2))
    tr[..., 0] = 500 + a @ p[:, :2].T
    tr[..., 1] = 400 + p[None, :, 2]
    return tr + rng.normal(0, noise, tr.shape)


def test_default_closed_fit_matches_truth_on_a_closed_breath():
    """The default path (smoothing 1e-3, mu from measured sigma, closed): nothing else checks it against truth."""
    p = loop()
    r = fuse(project(p), ANG9)
    assert r.closed and (r.xyz_px[-1] == 0).all()
    assert np.abs(r.xyz_px - p).max() < 0.05
    assert r.closure_gap_norm_px < 1.0 and not r.closure_warning()


def test_EXPOSES_seam_mismatch_inflates_sigma_and_mu():
    """Exact picks, breath ends 15 px off its start. Pick noise is 0, but the closed fit's residuals at the seam
    (pinned last frame vs. clicks there) are counted as pick noise: sigma 1.3 px instead of 0.34 (open fit), mu ~15x, so
    the in-plane pull shrinks x/y everywhere (fusion.py: lat_res over all k >= 1 incl. the seam)."""
    p = loop() + ramp_end([10.0, -5.0, 10.0])
    closed, opened = fuse(project(p), ANG9), fuse(project(p), ANG9, closed=False)
    assert opened.sigma_px < 0.5
    assert closed.sigma_px < 0.5, (closed.sigma_px, opened.sigma_px)


def test_forced_closure_distortion_stays_near_the_seam():
    """Default smoothing: 0.5 s (15 frames) away from the seam on either side the forced closure moves the path by
    under 10 % of the end offset (measured: end side 1.0 px of 15, start side 0.3 px)."""
    D = np.array([10.0, -5.0, 10.0])
    p = loop() + ramp_end(D)
    r = fuse(project(p), ANG9)
    err = np.linalg.norm(r.xyz_px - p, axis=1)
    far = np.r_[15:L - 16]
    assert err[far].max() < 0.1 * np.linalg.norm(D), err[far].max()
    assert err[-1] == pytest.approx(np.linalg.norm(D))          # the seam itself is pinned, by design


def test_closure_gap_is_the_default_open_fit_end():
    """Gap = end of the open fit with the SAME lambda and mu (the existing test only checks it with mu = 0)."""
    p = loop() + ramp_end([6.0, 3.0, -4.0])
    tr = project(p, noise=1.5, seed=2)
    r = fuse(tr, ANG9)
    o = fuse(tr, ANG9, closed=False, sigma_px=r.sigma_px)
    np.testing.assert_allclose(r.closure_gap_px, o.xyz_px[-1], atol=1e-9)
    np.testing.assert_allclose(r.last_offset_px[:, 1], tr[:, -1, 1] - tr[:, 0, 1])


@pytest.mark.parametrize("mmpp", [None, 0.1, 0.4])
def test_closure_warning_threshold_both_sides(mmpp):
    lim = 5.0 if mmpp is None else 1.0 / mmpp                  # README: 1 mm, 5 px unscaled (literal on purpose)
    for f, warn in ((0.9, False), (1.1, True)):
        d = f * lim
        p = loop() + ramp_end([d, 0.0, 0.0])
        r = fuse(project(p), ANG9, mm_per_px=mmpp, smoothing=1e-6, mu=0.0)    # gap ~ d
        assert r.closure_gap_norm_px == pytest.approx(d, rel=0.05)
        assert r.closure_warning() is warn, (mmpp, f)
        if mmpp:
            np.testing.assert_allclose(r.summary()["closure_gap_mm"], r.closure_gap_px * mmpp)

