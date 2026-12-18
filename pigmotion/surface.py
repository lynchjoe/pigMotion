"""Skin surface from per-angle skin lines, and the two-speed sound-speed volume built from it.

World frame as in fusion.py: the probe rotates about its central depth axis = world z, +z deeper (image
down); video i has image-right along a_i = fusion.lateral_axes (cos t_i, s sin t_i), s = -1 with flip_y
(components exchanged with ref_axis "y"), times x_sign.
With origin (ox, oy) px and m = mm_per_px, a skin-line point (px, py) of video i is at
    r = x_sign (px - ox) m   signed lateral position along a_i,    z = (py - oy) m
so z < 0 is above the origin (toward the transducer): the skin normally has z < 0, the origin is in tissue.
Image geometry is used as drawn: no sound-speed correction of depth or of the lateral scale.

Surface at time step k: every video with a line at k gives up to two spokes from the axis, r >= 0 at
azimuth phi_i = atan2(a_i.y, a_i.x) and r <= 0 at phi_i + 180 deg, each z(rho) with rho = |r| piecewise
linear over its measured range [rho_min, rho_max]. Spokes sharing an azimuth (mod 360) are averaged where
they overlap. At (rho, phi) the two angularly adjacent spokes (periodic) are each evaluated at rho, holding
the edge height outside their measured range, and blended linearly in phi; "measured" = rho inside the
equally blended [rho_min, rho_max]. One spoke alone gives a surface of revolution.

Volume: voxel centres at integer multiples of voxel_mm (the origin is a voxel centre), x = y = (-n..n) d
with n = ceil(half_width / d), z = (-m..b) d with m = round(depth_mm / d), b = round(below_mm / d).
tensor[ix, iy, iz] is the speed at (x_mm[ix], y_mm[iy], z_mm[iz]): c_above where z < skin height(x, y)
(water standoff), else c_below (tissue). Wider than the measured skin the surface continues at its edge
height (edge hold above).

Ray check (coverage): array aperture D on a sphere of radius R = depth_mm about the origin; rim half-angle
alpha = asin(D / 2R); the rim ray at azimuth phi is rho = -z tan(alpha), z in [-R cos(alpha), 0]. Every ray
of the cone enters the skin at rho <= the rim ray's crossing, so the surface is measured wherever the beam
passes iff, for every phi, crossing(phi) <= measured rho_max(phi) and rho_min(phi) = 0. That says nothing
about the box (reach = max over phi of the crossing's |x| or |y| must also fit its lateral half-extent) nor
about how far apart in azimuth the skin lines are (max_gap_deg).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fusion import lateral_axes
from .session import Session, atomic_write_text

__all__ = ["profile_mm", "height_map", "axis_mismatch_mm", "measured_radius_mm", "grid", "volume_from_height",
           "Coverage", "coverage", "SurfaceResult", "build", "save_surface", "load_surface", "volume",
           "write_tensors", "CONVENTIONS", "FORMAT_VERSION"]

FORMAT_VERSION = 1
TWO_PI = 2 * math.pi
RHO_STEP_MM = 0.1        # sampling of the rim ray in coverage()
HOLE_TOL_MM = 1e-6       # rho_min above this = the axis is not covered

CONVENTIONS = {
    "frame": "world frame fixed to the probe's rotation axis; origin = the point picked on the central depth "
             "axis (origin_px in the images); x and y are the axes named in the Orientation step (right_at_0, "
             "right_at_90). With ref_axis x and flip_y stating the probe's turning sense: seen from the "
             "transducer looking along +z, +y is 90 deg counter-clockwise from +x, so (x, y, z) is LEFT-handed "
             "and (x, y, -z) is right-handed; `handedness` states it for this file's labels",
    "z": "along the probe's central depth axis, +z deeper (image down); z < 0 is toward the transducer",
    "x_y": "video at angle theta has image-right along (cos theta, sin theta) in x-y, (cos theta, -sin theta) "
           "if flip_y, the two components exchanged if ref_axis is y; multiplied by x_sign (-1 if image-left "
           "is +ref_axis on the reference video)",
    "azimuth_deg": "videos[].azimuth_deg = atan2(y, x) of that video's +lateral axis; its image-right side is "
                   "at azimuth_deg when x_sign = +1 and at azimuth_deg + 180 when x_sign = -1",
    "array": "ray check only: the array lies on the sphere of radius depth_mm about the origin on the z < 0 "
             "side, apex (0, 0, -depth_mm), rim at rho = aperture_mm / 2",
    "units": "mm for lengths, m/s for speeds, s for t_s",
    "tensor": "volume(k)[ix, iy, iz] is the sound speed at (x_mm[ix], y_mm[iy], z_mm[iz]), float32; voxel "
              "centres are integer multiples of voxel_mm, so the origin is the voxel with x = y = z = 0",
    "speeds": "c_above_m_s where z < height_mm[t, ix, iy] (water standoff, also where the probe cannot see), "
              "c_below_m_s elsewhere (tissue)",
    "height_mm": "z of the skin at (x_mm[ix], y_mm[iy]) for time step t; normally negative",
    "measured": "True where the skin height is interpolated between measured skin lines; False where it is "
                "the edge-held continuation",
    "edge_hold": "outside a skin line's measured range the surface continues at that line's edge height "
                 "(laterally beyond the measured skin, and inside a line that does not reach the axis)",
    "interpolation": "linear along each skin line, linear in azimuth between neighbouring lines",
    "depth_scale": "image geometry as drawn: no sound-speed depth correction",
    "frames": "synced slice index k of each time step; video frame = start + k; t_s = k / fps",
    "coverage": "ray check with aperture_mm on a sphere of radius depth_mm about the origin: coverage_ok is "
                "False where the cone from the array rim to the origin meets the skin outside the measured "
                "footprint, the axis is not covered (coverage_hole_mm > 0) or the skin is above the array rim "
                "(coverage_rim_in_tissue); coverage_margin_mm = min over azimuth of (measured radius - crossing "
                "radius); coverage_reach_mm = largest |x| or |y| at which the cone meets the skin, to compare "
                "with the box (x_mm[-1] + voxel_mm / 2); max_gap_deg = largest azimuth gap between "
                "neighbouring skin lines, across which the surface is interpolated",
}


def _geometry(session: Session) -> tuple[float, float, float]:
    """(ox, oy, mm_per_px); ValueError naming what is missing."""
    if session.origin is None:
        raise ValueError("origin not set")
    m = session.scale.mm_per_px
    if m is None:
        raise ValueError("scale not set (the surface is in mm)")
    return session.origin[0], session.origin[1], m


def profile_mm(session: Session, i: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Video i's skin line at slice k as (r_mm, z_mm), r ascending: the control points, plus the r = 0
    crossing when the line covers the axis."""
    ox, oy, m = _geometry(session)
    pts = session.videos[i].profiles.get(int(k))
    if pts is None:
        raise ValueError(f"{session.videos[i].name}: no skin line at frame {k}")
    p = np.asarray(pts, float)
    r = session.x_sign * (p[:, 0] - ox) * m
    z = (p[:, 1] - oy) * m
    if r[0] > r[-1]:
        r, z = r[::-1], z[::-1]
    if r[0] < 0 < r[-1] and not np.any(r == 0):
        j = int(np.searchsorted(r, 0.0))
        z = np.insert(z, j, np.interp(0.0, r, z))
        r = np.insert(r, j, 0.0)
    return r, z


@dataclass
class _Spokes:
    """Spokes of one time step, ascending azimuth in [0, 2 pi)."""
    phi: np.ndarray
    rho: list[np.ndarray]
    z: list[np.ndarray]
    rmin: np.ndarray
    rmax: np.ndarray
    n_views: int

    def max_gap_deg(self) -> float:
        """Largest azimuth gap between neighbouring spokes (360 with one)."""
        if len(self.phi) < 2:
            return 360.0
        return float(np.degrees(np.max(np.diff(np.concatenate([self.phi, self.phi[:1] + TWO_PI])))))

    def eval(self, rho, phi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(z, rho_min, rho_max) at polar points (same-shape arrays): module docstring."""
        rho = np.asarray(rho, float)
        phi = np.mod(np.asarray(phi, float), TWO_PI)
        n = len(self.phi)
        if n == 1:
            return (np.interp(rho, self.rho[0], self.z[0]), np.full(rho.shape, self.rmin[0]),
                    np.full(rho.shape, self.rmax[0]))
        j0 = (np.searchsorted(self.phi, phi, side="right") - 1) % n
        j1 = (j0 + 1) % n
        w = np.mod(phi - self.phi[j0], TWO_PI) / np.mod(self.phi[j1] - self.phi[j0], TWO_PI)
        z0, z1 = np.empty(rho.shape), np.empty(rho.shape)
        for s in range(n):
            for j, out in ((j0, z0), (j1, z1)):
                sel = j == s
                if sel.any():
                    out[sel] = np.interp(rho[sel], self.rho[s], self.z[s])
        return ((1 - w) * z0 + w * z1, (1 - w) * self.rmin[j0] + w * self.rmin[j1],
                (1 - w) * self.rmax[j0] + w * self.rmax[j1])


def _merge(group: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Spokes at one azimuth -> one: at each knot the mean of the spokes covering it (of all, edge-held,
    where none does)."""
    if len(group) == 1:
        return group[0]
    knots = np.unique(np.concatenate([r for r, _ in group]))
    held = np.stack([np.interp(knots, r, z) for r, z in group])
    cover = np.stack([(knots >= r[0]) & (knots <= r[-1]) for r, _ in group])
    cnt = cover.sum(axis=0)
    z = np.where(cnt > 0, (held * cover).sum(axis=0) / np.maximum(cnt, 1), held.mean(axis=0))
    return knots, z


def _spokes(session: Session, k: int) -> _Spokes:
    by: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {}
    n_views = 0
    for i, v in enumerate(session.videos):
        if k not in v.profiles:
            continue
        n_views += 1
        r, z = profile_mm(session, i, k)
        ax, ay = session.lateral_axis(i)
        deg = math.degrees(math.atan2(ay, ax))
        for side, d in ((r >= 0, deg), (r <= 0, deg + 180.0)):
            if side.sum() < 2:
                continue
            rho, zz = np.abs(r[side]), z[side]
            if rho[0] > rho[-1]:
                rho, zz = rho[::-1], zz[::-1]
            by.setdefault(round(d % 360.0, 6) % 360.0, []).append((rho, zz))
    if not by:
        raise ValueError(f"no skin lines at frame {k}")
    degs = sorted(by)
    merged = [_merge(by[d]) for d in degs]
    return _Spokes(phi=np.radians(degs), rho=[m[0] for m in merged], z=[m[1] for m in merged],
                   rmin=np.array([m[0][0] for m in merged]), rmax=np.array([m[0][-1] for m in merged]),
                   n_views=n_views)


def _polar(x_mm, y_mm) -> tuple[np.ndarray, np.ndarray]:
    X, Y = np.meshgrid(np.asarray(x_mm, float), np.asarray(y_mm, float), indexing="ij")
    return np.hypot(X, Y), np.arctan2(Y, X)


def _height(sp: _Spokes, rho: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z, rmin, rmax = sp.eval(rho, phi)
    return z, (rho >= rmin - 1e-9) & (rho <= rmax + 1e-9)


def height_map(session: Session, k: int, x_mm, y_mm) -> tuple[np.ndarray, np.ndarray]:
    """Skin height z (nx, ny) in mm at the grid points (x_mm[ix], y_mm[iy]) for time step k, and the
    measured mask (False = edge-held continuation). ValueError when no video has a skin line at k."""
    return _height(_spokes(session, int(k)), *_polar(x_mm, y_mm))


def axis_mismatch_mm(session: Session, k: int) -> float:
    """max - min over videos of the skin height at r = 0 (every plane contains the axis, so ~0 when the
    origin column and the lines are right); NaN with fewer than 2 videos covering the axis."""
    z0 = []
    for i, v in enumerate(session.videos):
        if k in v.profiles:
            r, z = profile_mm(session, i, k)
            if r[0] <= 0 <= r[-1]:
                z0.append(float(np.interp(0.0, r, z)))
    return max(z0) - min(z0) if len(z0) >= 2 else float("nan")


def _profile_frames(session: Session) -> list[int]:
    """k in [0, L) where at least one video has a skin line."""
    L = session.common_length()
    return sorted({k for v in session.videos for k in v.profiles if L is None or k < L})


def measured_radius_mm(session: Session, k: int | None = None) -> float:
    """Smallest measured spoke length rho_max at step k, or over every step with a skin line when k is None:
    the largest half-width that needs no edge hold along the measured directions. NaN without skin lines."""
    ks = _profile_frames(session) if k is None else [int(k)]
    r = [float(_spokes(session, kk).rmax.min()) for kk in ks if any(kk in v.profiles for v in session.videos)]
    return min(r) if r else float("nan")


def _axes(vol, half_width_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = vol.voxel_mm
    n = max(0, math.ceil(half_width_mm / d - 1e-9))
    m, b = round(vol.depth_mm / d), round(vol.below_mm / d)
    xy = np.arange(-n, n + 1) * d
    return xy, xy.copy(), np.arange(-m, b + 1) * d


def grid(session: Session) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel-centre coordinates (x_mm, y_mm, z_mm) of the volume (module docstring). The half-width is
    volume.half_width_mm, or measured_radius_mm(session) when that is None."""
    session.volume.validate()
    half = session.volume.half_width_mm
    if half is None:
        half = measured_radius_mm(session)
        if not math.isfinite(half):
            raise ValueError("no skin lines: enter a half-width or segment the skin first")
    return _axes(session.volume, half)


def volume_from_height(z_map: np.ndarray, z_mm: np.ndarray, c_above: float, c_below: float) -> np.ndarray:
    """float32 (nx, ny, nz): c_above where z_mm[iz] < z_map[ix, iy], else c_below."""
    above = np.asarray(z_mm)[None, None, :] < np.asarray(z_map)[:, :, None]
    return np.where(above, np.float32(c_above), np.float32(c_below))


@dataclass
class Coverage:
    ok: bool                       # the cone meets the skin inside the measured footprint at every azimuth
    margin_mm: float               # min over phi of measured rho_max - crossing rho (negative: outside)
    phi_worst_deg: float           # azimuth of that minimum
    hole_mm: float                 # max over phi of the measured rho_min (> 0: the axis is not covered)
    rim_in_tissue: bool            # the skin is above the array rim at some azimuth
    alpha_deg: float               # rim half-angle asin(D / 2R)
    reach_mm: float                # max over phi of the crossing's |x| or |y|: the half-width the box needs
    phi_deg: np.ndarray            # (P,) sampled azimuths
    crossing_rho_mm: np.ndarray    # (P,) where the rim ray enters the skin (0: it reaches the origin in water)
    measured_rho_mm: np.ndarray    # (P,) measured rho_max


def _coverage(sp: _Spokes, aperture_mm: float, radius_mm: float, dphi_deg: float) -> Coverage:
    half = aperture_mm / 2
    alpha = math.asin(half / radius_mm)
    n_phi = max(4, math.ceil(360.0 / dphi_deg))
    # the measured radius is piecewise linear in phi with its minima at the spokes: sample them exactly
    phi = np.unique(np.concatenate([np.arange(n_phi) * (TWO_PI / n_phi), sp.phi]))
    n_phi = len(phi)
    n_rho = max(2, math.ceil(half / RHO_STEP_MM) + 1)
    rho = np.linspace(0.0, half, n_rho)
    P, Rr = np.meshgrid(phi, rho, indexing="ij")
    zs, rmin, rmax = sp.eval(Rr, P)
    g = zs + Rr / math.tan(alpha)                  # > 0: the ray is above the skin (in water)
    inside = g <= 0
    any_in = inside.any(axis=1)
    last = n_rho - 1 - np.argmax(inside[:, ::-1], axis=1)      # outermost sample in tissue
    j = np.minimum(last, n_rho - 2)
    rows = np.arange(n_phi)
    g0, g1 = g[rows, j], g[rows, j + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(g1 > g0, -g0 / (g1 - g0), 1.0)
    cross = rho[j] + np.clip(t, 0.0, 1.0) * (rho[1] - rho[0])
    rim_in = inside[:, -1]
    cross = np.where(rim_in, half, np.where(any_in, cross, 0.0))
    margin = rmax[:, 0] - cross
    w = int(np.argmin(margin))
    hole = float(rmin[:, 0].max())
    reach = float(np.max(cross * np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi)))))
    return Coverage(ok=bool(margin[w] >= 0 and hole <= HOLE_TOL_MM and not rim_in.any()),
                    margin_mm=float(margin[w]), phi_worst_deg=float(np.degrees(phi[w])), hole_mm=hole,
                    rim_in_tissue=bool(rim_in.any()), alpha_deg=math.degrees(alpha), reach_mm=reach,
                    phi_deg=np.degrees(phi),
                    crossing_rho_mm=cross, measured_rho_mm=rmax[:, 0].copy())


def coverage(session: Session, k: int, dphi_deg: float = 2.0) -> Coverage | None:
    """Ray check at time step k (module docstring); None when volume.aperture_mm is not set."""
    vol = session.volume
    if vol.aperture_mm is None:
        return None
    vol.validate()
    return _coverage(_spokes(session, int(k)), vol.aperture_mm, vol.depth_mm, dphi_deg)


@dataclass
class SurfaceResult:
    frames: np.ndarray               # (T,) synced slice index k of each time step
    t_s: np.ndarray                  # (T,) k / fps
    height_mm: np.ndarray            # (T, nx, ny) float32 skin height z(x, y)
    measured: np.ndarray             # (T, nx, ny) bool: False = edge-held continuation
    x_mm: np.ndarray                 # (nx,)
    y_mm: np.ndarray                 # (ny,)
    z_mm: np.ndarray                 # (nz,)
    c_above_m_s: float
    c_below_m_s: float
    voxel_mm: float
    n_views: np.ndarray              # (T,) videos with a skin line at k
    axis_mismatch_mm: np.ndarray     # (T,) NaN with < 2 videos covering the axis
    coverage_ok: np.ndarray          # (T,) bool; True without an aperture
    coverage_margin_mm: np.ndarray   # (T,) NaN without an aperture
    measured_radius_mm: np.ndarray   # (T,) smallest measured spoke length
    coverage_reach_mm: np.ndarray    # (T,) largest |x| or |y| where the cone meets the skin; NaN without an aperture
    coverage_hole_mm: np.ndarray     # (T,) radius around the axis no skin line covers; NaN without an aperture
    coverage_rim_in_tissue: np.ndarray   # (T,) bool: the skin is above the array rim
    max_gap_deg: np.ndarray          # (T,) largest azimuth gap between neighbouring skin lines
    angles_deg: np.ndarray           # (V,)
    names: list[str] = field(default_factory=list)
    mm_per_px: float = float("nan")
    origin_px: tuple[float, float] = (float("nan"), float("nan"))
    fps: float = 30.0
    x_sign: int = 1
    flip_y: bool = False
    ref_axis: str = "x"
    depth_mm: float = float("nan")
    below_mm: float = 0.0
    half_width_mm: float = float("nan")      # the half-width used (entered, or the measured radius)
    aperture_mm: float | None = None

    @property
    def length(self) -> int:
        return len(self.frames)

    @property
    def shape(self) -> tuple[int, int, int]:
        """(nx, ny, nz) of one tensor."""
        return len(self.x_mm), len(self.y_mm), len(self.z_mm)

    @property
    def box_half_mm(self) -> float:
        """Lateral half-extent of the voxel box (outer voxel edge)."""
        return float(self.x_mm[-1] + self.voxel_mm / 2)

    @property
    def cone_outside_box(self) -> np.ndarray:
        """(T,) bool: the beam cone meets the skin outside the tensor's lateral extent."""
        with np.errstate(invalid="ignore"):
            return self.coverage_reach_mm > self.box_half_mm + 1e-9

    def index_of(self, k: int) -> int:
        """Position in `frames` of synced slice index k; KeyError if that step was not built."""
        j = np.flatnonzero(self.frames == int(k))
        if j.size == 0:
            raise KeyError(f"time step {k} is not in this surface (frames {self.frames.min()}..{self.frames.max()})")
        return int(j[0])

    def volume(self, k_index: int) -> np.ndarray:
        """float32 sound-speed tensor (nx, ny, nz) in m/s of the k_index-th time step (a position in
        `frames`, not a slice index: see index_of / the module-level volume())."""
        return volume_from_height(self.height_mm[k_index], self.z_mm, self.c_above_m_s, self.c_below_m_s)

    def summary(self) -> dict:
        """JSON-able size and QA summary."""
        f = lambda a: None if not np.isfinite(a) else float(a)
        fin = lambda a: a[np.isfinite(a)]
        mis, mar = fin(self.axis_mismatch_mm), fin(self.coverage_margin_mm)
        bad = [int(k) for k in self.frames[~self.coverage_ok]]
        worst = int(self.frames[int(np.nanargmin(self.coverage_margin_mm))]) if mar.size else None
        return {
            "time_steps": self.length,
            "tensor_shape": list(self.shape),
            "tensor_mbytes": float(np.prod(self.shape)) * 4 / 1e6,
            "voxel_mm": self.voxel_mm,
            "half_width_mm": f(self.half_width_mm),
            "measured_radius_mm_min": f(self.measured_radius_mm.min()) if self.length else None,
            "edge_held": bool(self.length and not self.measured.all()),
            "measured_fraction": float(self.measured.mean()) if self.length else None,
            "n_views_min": int(self.n_views.min()) if self.length else None,
            "n_views_max": int(self.n_views.max()) if self.length else None,
            "skin_z_mm_min": f(self.height_mm.min()) if self.length else None,
            "skin_z_mm_max": f(self.height_mm.max()) if self.length else None,
            "axis_mismatch_mm_max": float(mis.max()) if mis.size else None,
            "axis_mismatch_mm_median": float(np.median(mis)) if mis.size else None,
            "aperture_mm": self.aperture_mm,
            "coverage_checked": self.aperture_mm is not None,
            "coverage_bad_frames": bad,
            "coverage_margin_mm_min": float(mar.min()) if mar.size else None,
            "coverage_worst_frame": worst,
            "coverage_hole_frames": [int(k) for k in self.frames[np.nan_to_num(self.coverage_hole_mm) > HOLE_TOL_MM]],
            "coverage_rim_in_tissue_frames": [int(k) for k in self.frames[self.coverage_rim_in_tissue]],
            "box_half_mm": self.box_half_mm if self.length else None,
            "coverage_reach_mm_max": float(fin(self.coverage_reach_mm).max()) if mar.size else None,
            "cone_outside_box_frames": [int(k) for k in self.frames[self.cone_outside_box]],
            "max_gap_deg_max": float(self.max_gap_deg.max()) if self.length else None,
        }


def build(session: Session, ks: Iterable[int] | None = None, progress: Callable[[int, int], None] | None = None,
          cancel: Callable[[], bool] | None = None) -> SurfaceResult | None:
    """Height maps and QA for the time steps ks (default: every k in [0, L) where at least one video has a
    skin line; a step is built from whichever videos have one). ValueError when the origin, the scale, the
    common length or the skin lines are missing. Returns None when cancel() returns True."""
    ox, oy, m = _geometry(session)
    L = session.common_length()
    if L is None:
        raise ValueError("common length undetermined; set start (and end) frames first")
    vol = session.volume
    vol.validate()
    have = _profile_frames(session)
    if not have:
        raise ValueError("no skin lines")
    ks = have if ks is None else [int(k) for k in ks]
    missing = sorted(set(ks) - set(have))
    if missing or not ks:
        raise ValueError(f"no skin line in any video at frame(s) {missing}" if missing else "no time steps")
    spokes = {k: _spokes(session, k) for k in (have if vol.half_width_mm is None else ks)}
    half = vol.half_width_mm if vol.half_width_mm is not None else min(float(s.rmax.min()) for s in spokes.values())
    x_mm, y_mm, z_mm = _axes(vol, half)
    rho, phi = _polar(x_mm, y_mm)
    T = len(ks)
    height = np.empty((T, len(x_mm), len(y_mm)), np.float32)
    measured = np.empty(height.shape, bool)
    n_views = np.zeros(T, int)
    mismatch = np.full(T, np.nan)
    cov_ok = np.ones(T, bool)
    cov_margin = np.full(T, np.nan)
    radius = np.empty(T)
    reach, hole, gap = np.full(T, np.nan), np.full(T, np.nan), np.empty(T)
    rim_in = np.zeros(T, bool)
    for t, k in enumerate(ks):
        if cancel is not None and cancel():
            return None
        sp = spokes[k]
        height[t], measured[t] = _height(sp, rho, phi)
        n_views[t] = sp.n_views
        radius[t] = sp.rmax.min()
        gap[t] = sp.max_gap_deg()
        mismatch[t] = axis_mismatch_mm(session, k)
        if vol.aperture_mm is not None:
            c = _coverage(sp, vol.aperture_mm, vol.depth_mm, 2.0)
            cov_ok[t], cov_margin[t] = c.ok, c.margin_mm
            reach[t], hole[t], rim_in[t] = c.reach_mm, c.hole_mm, c.rim_in_tissue
        if progress is not None:
            progress(t + 1, T)
    fps_list = [v.fps for v in session.videos if v.fps]
    fps = float(np.median(fps_list)) if fps_list else 30.0
    frames = np.asarray(ks, int)
    return SurfaceResult(
        frames=frames, t_s=frames / fps, height_mm=height, measured=measured, x_mm=x_mm, y_mm=y_mm, z_mm=z_mm,
        c_above_m_s=float(vol.c_above_m_s), c_below_m_s=float(vol.c_below_m_s), voxel_mm=float(vol.voxel_mm),
        n_views=n_views, axis_mismatch_mm=mismatch, coverage_ok=cov_ok, coverage_margin_mm=cov_margin,
        measured_radius_mm=radius, coverage_reach_mm=reach, coverage_hole_mm=hole, coverage_rim_in_tissue=rim_in,
        max_gap_deg=gap, angles_deg=np.array([v.angle_deg for v in session.videos], float),
        names=[v.name for v in session.videos], mm_per_px=float(m), origin_px=(float(ox), float(oy)), fps=fps,
        x_sign=session.x_sign, flip_y=bool(session.flip_y), ref_axis=session.ref_axis,
        depth_mm=float(vol.depth_mm),
        below_mm=float(vol.below_mm), half_width_mm=float(half), aperture_mm=vol.aperture_mm,
    )


# -- files ---------------------------------------------------------------------
_SCALARS = ("c_above_m_s", "c_below_m_s", "voxel_mm", "mm_per_px", "fps", "depth_mm", "below_mm", "half_width_mm")
_ARRAYS = ("frames", "t_s", "height_mm", "measured", "x_mm", "y_mm", "z_mm", "n_views", "axis_mismatch_mm",
           "coverage_ok", "coverage_margin_mm", "measured_radius_mm", "coverage_reach_mm", "coverage_hole_mm",
           "coverage_rim_in_tissue", "max_gap_deg", "angles_deg")


def _atomic_np(path: Path, write: Callable) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_surface(result: SurfaceResult, session: Session, path: str | Path) -> tuple[Path, Path]:
    """Write <name>.npz (everything load_surface / volume() need) and <name>.json (conventions in words,
    per-video inputs, settings, QA summary, the full session) side by side. Atomic; returns both paths."""
    npz = Path(path).with_suffix(".npz")
    js = npz.with_suffix(".json")
    arrays = {name: getattr(result, name) for name in _ARRAYS}
    arrays.update({name: np.float64(getattr(result, name)) for name in _SCALARS})
    arrays.update(names=np.array(result.names, dtype=str), origin_px=np.array(result.origin_px, float),
                  x_sign=np.int64(result.x_sign), flip_y=np.bool_(result.flip_y), ref_axis=np.str_(result.ref_axis),
                  aperture_mm=np.float64(np.nan if result.aperture_mm is None else result.aperture_mm),
                  format_version=np.int64(FORMAT_VERSION))
    _atomic_np(npz, lambda f: np.savez_compressed(f, **arrays))

    sd = session.to_dict(base_dir=js.parent)
    d = {
        "format_version": FORMAT_VERSION,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "npz": npz.name,
        "usage": "pigmotion.surface.volume(npz_path, k) -> float32 (nx, ny, nz) sound speed in m/s at step k; "
                 "load_surface(npz_path) for the height maps and axes",
        "conventions": {**CONVENTIONS, "x_positive": session.x_positive, "x_sign": session.x_sign,
                        "flip_y": session.flip_y, "ref_axis": session.ref_axis,
                        "right_at_0": session.right_side(0),
                        "right_at_90": session.right_side(90) if session.orientation_complete() else None,
                        "handedness": session.handedness_text(),
                        "reference_video": session.reference_video_index()},
        "arrays": {
            "frames": "(T,) synced slice index k", "t_s": "(T,) s", "height_mm": "(T, nx, ny) float32",
            "measured": "(T, nx, ny) bool", "x_mm": "(nx,)", "y_mm": "(ny,)", "z_mm": "(nz,)",
            "n_views": "(T,) videos with a skin line", "axis_mismatch_mm": "(T,) spread of the skin height "
            "on the axis between videos", "coverage_ok": "(T,) bool", "coverage_margin_mm": "(T,)",
            "measured_radius_mm": "(T,) smallest measured skin-line length from the axis",
            "coverage_reach_mm": "(T,)", "coverage_hole_mm": "(T,)", "coverage_rim_in_tissue": "(T,) bool",
            "max_gap_deg": "(T,)",
            "angles_deg": "(V,)", "names": "(V,)", "origin_px": "(2,)",
        },
        "grid": {
            "shape": list(result.shape),
            "origin_index": [int(np.argmin(np.abs(a))) for a in (result.x_mm, result.y_mm, result.z_mm)],
            "x_mm": [float(result.x_mm[0]), float(result.x_mm[-1])],
            "y_mm": [float(result.y_mm[0]), float(result.y_mm[-1])],
            "z_mm": [float(result.z_mm[0]), float(result.z_mm[-1])],
            "note": "first and last voxel centres; each voxel extends voxel_mm / 2 beyond its centre",
        },
        "settings": {
            "volume": sd["volume"], "skin_detector": sd["skin"], "half_width_mm_used": result.half_width_mm,
            "origin_px": list(result.origin_px), "mm_per_px": result.mm_per_px, "fps": result.fps,
            "scale": {**sd["scale"], "px_distance": session.scale.px_distance},
            "common_length": session.common_length(),
        },
        "videos": [
            {"name": v.name, "path": sd["videos"][i]["path"], "angle_deg": v.angle_deg,
             "azimuth_deg": math.degrees(math.atan2(*session.lateral_axis(i)[::-1])),
             "start": v.start, "end": v.end if session.use_end_frames else None,
             "data_length": session.data_length(i), "skin_line_frames": len(v.profiles),
             "pinned": sorted(v.pinned)}
            for i, v in enumerate(session.videos)
        ],
        "qa": result.summary(),
        "session": "@SESSION@",
    }
    # the session (every skin line) is spliced in compact so the words above stay readable
    text = json.dumps(d, indent=1).replace('"@SESSION@"', json.dumps(sd, separators=(",", ":")))
    atomic_write_text(js, text)
    return npz, js


def load_surface(npz_path: str | Path) -> SurfaceResult:
    """SurfaceResult from the .npz alone (no session, no pickle)."""
    with np.load(Path(npz_path), allow_pickle=False) as f:
        ver = int(f["format_version"])
        if ver > FORMAT_VERSION:
            raise ValueError(f"unsupported surface file version {ver} (this build reads <= {FORMAT_VERSION})")
        ap = float(f["aperture_mm"])
        return SurfaceResult(
            **{name: f[name] for name in _ARRAYS}, **{name: float(f[name]) for name in _SCALARS},
            names=[str(n) for n in f["names"]], origin_px=tuple(float(c) for c in f["origin_px"]),
            x_sign=int(f["x_sign"]), flip_y=bool(f["flip_y"]),
            ref_axis=str(f["ref_axis"]) if "ref_axis" in f else "x",     # absent before the 0 deg axis choice
            aperture_mm=None if math.isnan(ap) else ap,
        )


def volume(source: str | Path | SurfaceResult, k: int) -> np.ndarray:
    """float32 sound-speed tensor (nx, ny, nz) in m/s at synced slice index k (a value of `frames`).
    source: a SurfaceResult or the path of a saved .npz. KeyError if step k was not built."""
    res = source if isinstance(source, SurfaceResult) else load_surface(source)
    return res.volume(res.index_of(k))


def write_tensors(result: SurfaceResult, out_dir: str | Path, ks: Iterable[int] | None = None,
                  stem: str = "sound_speed") -> list[Path]:
    """One <stem>_<k:04d>.npy float32 (nx, ny, nz) per synced slice index in ks (default: every step)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [int(k) for k in (result.frames if ks is None else ks)]
    idx = [result.index_of(k) for k in ks]           # fail before writing anything
    paths = []
    for k, j in zip(ks, idx):
        p = out_dir / f"{stem}_{k:04d}.npy"
        _atomic_np(p, lambda f, j=j: np.save(f, result.volume(j)))
        paths.append(p)
    return paths
