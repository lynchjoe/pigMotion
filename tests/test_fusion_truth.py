"""The DEFAULT fit (smoothing 1e-3, measured sigma -> mu, closed loop) against synthetic ground truth.

Smooth closed breath (x 15, y +-7.5, z 60 px), 9 views over 180 deg, three visibility cases:
all views see it; mixed (a view sees it while the out-of-plane offset is <= 4 px: 1..9 views, mean 3.6);
and a stretch (frames 50..61) seen by nobody. Bounds are ~1.3x the RMS measured over seeds 0..5
(fix round 5); with pick noise the mixed-visibility x/y gain is a strict xfail (see MIXED_GAIN).
"""
import numpy as np
import pytest

from pigmotion.fusion import fuse

ANG = np.arange(0, 180, 20.0)
L = 131
PH = 2 * np.pi * np.arange(L) / (L - 1)
P = np.column_stack([15 * (1 - np.cos(PH)) / 2, 7.5 * np.sin(PH), 60 * (1 - np.cos(PH)) / 2])
SEEDS = range(6)
# Dead-zone fit, 3 px picks, mixed visibility: x gain 0.96, y gain 1.10 (x/y RMS 1.81 / 2.51 px). Not the old
# pull (that is gone: all / gap now 1.00); here single-view frames have no perpendicular data inside the dead
# zone, and which view sees the feature depends on where it truly is. Reported to the user; not loosened.
MIXED_GAIN = pytest.mark.xfail(strict=True, reason="dead-zone fit: mixed-visibility x/y gain 0.96/1.10 at 3 px "
                                                   "picks; reported, awaiting a decision")


def _vis(case):
    v = np.ones((len(ANG), L), bool)
    if case == "mixed":
        t = np.radians(ANG)[:, None]
        v = np.abs(-np.sin(t) * P[None, :, 0] + np.cos(t) * P[None, :, 1]) <= 4.0
        v[:, 0] = True
    elif case == "gap":
        v[:, 50:62] = False
    return v


def _tracks(case, noise, seed):
    rng = np.random.default_rng(seed)
    t = np.radians(ANG)
    a = np.stack([np.cos(t), np.sin(t)], -1)
    tr = np.empty((len(ANG), L, 2))
    tr[..., 0] = 500 + a @ P[:, :2].T
    tr[..., 1] = 400 + P[None, :, 2]
    tr += rng.normal(0, noise, tr.shape)
    tr[~_vis(case)] = np.nan
    return tr


def _runs(case, noise):
    rs = [fuse(_tracks(case, noise, sd), ANG) for sd in (SEEDS if noise else [0])]
    rms = np.mean([np.sqrt(np.mean((r.xyz_px - P) ** 2, 0)) for r in rs], 0)
    gain = np.mean([(r.xyz_px * P).sum(0) / (P * P).sum(0) for r in rs], 0)
    return rs, rms, gain


# (case, noise) -> per-axis RMS bound (px); measured means in the comment
RMS_BOUND = {
    ("all", 0.0): (0.05, 0.05, 0.05),        # 0.01 0.01 0.01
    ("mixed", 0.0): (0.15, 0.15, 0.1),       # 0.07 0.10 0.04
    ("gap", 0.0): (0.05, 0.05, 0.06),        # 0.01 0.01 0.03
    ("all", 1.5): (0.55, 1.25, 0.7),         # 0.38 0.93 0.50
    ("mixed", 1.5): (1.1, 1.4, 1.15),        # 0.84 1.05 0.88
    ("gap", 1.5): (0.55, 1.25, 0.7),         # 0.38 0.93 0.52
}


@pytest.mark.parametrize("case,noise", list(RMS_BOUND))
def test_default_fit_rms_and_depth_gain(case, noise):
    rs, rms, gain = _runs(case, noise)
    assert (rms <= RMS_BOUND[case, noise]).all(), rms
    assert gain[2] == pytest.approx(1.0, abs=0.01)                    # z: no in-plane pull
    for r in rs:
        assert np.isfinite(r.xyz_px).all() and (r.xyz_px[-1] == 0).all()
        if case == "gap":
            assert r.bridged_frames() == list(range(50, 62))
    if case == "gap":                                                  # inside the unseen stretch
        err = np.max([np.abs(r.xyz_px - P)[50:62].max(0) for r in rs], 0)
        assert (err <= ((0.1, 0.1, 0.15) if noise == 0 else (1.2, 2.2, 1.4))).all(), err


@pytest.mark.parametrize("case", ["all", "mixed", "gap"])
def test_default_fit_xy_gain_noise_free(case):
    _, _, gain = _runs(case, 0.0)
    assert np.abs(gain - 1).max() < 0.02, gain                        # measured: within 1.8 %


@pytest.mark.parametrize("case", ["all", pytest.param("mixed", marks=MIXED_GAIN), "gap"])
def test_EXPOSES_default_fit_xy_gain_with_pick_noise(case):
    """sigma = 3 px picks. Quadratic pull (before): x/y gain 0.93 (all, gap), 0.97 / 1.05 (mixed).
    Dead zone (now): 1.00 / 1.00 (all), 1.01 / 1.01 (gap), 0.96 / 1.10 (mixed). z 1.00 throughout."""
    _, _, gain = _runs(case, 3.0)
    assert np.abs(gain[:2] - 1).max() < 0.02, gain
