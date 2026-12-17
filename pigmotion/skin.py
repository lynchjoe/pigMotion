"""Skin-line detection: the first sustained dark-above / bright-below interface under the water standoff.

Works on a grid of col_step_px x ROW_STEP block means G (columns c, rows j; full-res x = (c + 1/2) col_step_px,
row boundary j at y = j ROW_STEP):
    O = vertical grey opening of G by thickness_px: bright structures thinner than that vanish (text, the
        probe-face arc, tick marks); the upper edge of anything thicker stays exactly where it was.
    E[j] = mean O[j : j+h] - mean O[j-h : j]                      edge strength at boundary j, h = EDGE_PX
    A[j] = exp(-sum O[j0 : j] ROW_STEP / (ref ATTEN_FRAC thickness_px))  "dark above": tissue already crossed
        on the way down from j0 (image top, or the top of the tracking band) fades deeper interfaces
    E is scaled by max(0, 1 - (local edge slope / max_slope)^2), the slope from the lateral gradient of O:
        this removes the sector's side edges, which also start bright tissue under black
    S = E A,  reward = min(S / s_ref, 1) - ON_COST                s_ref = median over columns of max_j S
The line is the path over consecutive columns maximising sum reward - SMOOTH_COST |dj| with |dj| per column
limited by max_slope (Viterbi; a path may start and stop anywhere, so it covers only the columns where the
interface pays: it ends where the skin meets the sector's side edges, which are steeper than max_slope).
Each column is then refined to sub-row precision (parabola through the edge strength of G itself, within
REFINE_ROWS of the path), smoothed laterally (3-column median, then a smooth_px mean) and simplified to
control points within tol_px of the dense line.
With a prior (the previous frame's line) rows farther than band_px from it are excluded, the prior is held
flat for band_px past its ends (the extent may grow or shrink by about that much per frame), j0 is the band
top and the reward loses PRIOR_COST (distance / band_px)^2: of two parallel interfaces a few px apart the
tracker stays on the one it was given (a hand-edited line), not necessarily the first from the image top.
That pull outweighs any edge beyond about band_px / 2, so when it finds nothing the frame is searched once
more without it (the band alone limits the search): a line that moved up to band_px in one frame is found.
Pixel coordinates are continuous (README): a boundary between pixel rows y-1 and y is at y.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import cv2
import numpy as np

from .session import SkinSettings

__all__ = ["SkinSettings", "detect_skin", "track_skin", "retrack_plan", "profile_y", "simplify"]

Points = list[tuple[float, float]]

ROW_STEP = 2          # px per grid row
EDGE_PX = 8           # h: half-height of the edge window
ATTEN_FRAC = 0.5      # attenuation length as a fraction of thickness_px
ON_COST = 0.25        # a column pays only where its edge exceeds this fraction of the typical edge
SMOOTH_COST = 0.05    # per grid row of |dj| between neighbouring columns
REFINE_ROWS = 2       # sub-row refinement looks this many grid rows either side of the path
PRIOR_COST = 3.0      # tracking: reward lost at band_px from the prior line (quadratic in the distance)
MIN_COLUMNS = 6       # shortest line accepted (grid columns)
MIN_FRACTION = 0.1    # ... and, without a prior, this fraction of the image width (the grey bar is no skin)


def profile_y(points: Sequence[tuple[float, float]], xs) -> np.ndarray:
    """y of the skin line at xs: linear between control points, NaN outside [x_first, x_last]."""
    p = np.asarray(points, float).reshape(-1, 2)
    xs = np.asarray(xs, float)
    if len(p) == 0:
        return np.full(xs.shape, np.nan)
    return np.interp(xs, p[:, 0], p[:, 1], left=np.nan, right=np.nan)


def simplify(points: Sequence[tuple[float, float]], tol_px: float = 1.0) -> Points:
    """Fewest-ish control points (a subset, ends kept) whose interpolation stays within tol_px (vertical
    distance) of every input point. Input must have strictly increasing x. Douglas-Peucker."""
    p = np.asarray(points, float).reshape(-1, 2)
    n = len(p)
    if n <= 2:
        return [(float(x), float(y)) for x, y in p]
    keep = np.zeros(n, bool)
    keep[[0, n - 1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        x = p[a + 1:b, 0]
        line = p[a, 1] + (p[b, 1] - p[a, 1]) * (x - p[a, 0]) / (p[b, 0] - p[a, 0])
        d = np.abs(p[a + 1:b, 1] - line)
        j = int(np.argmax(d))
        if d[j] > tol_px:
            m = a + 1 + j
            keep[m] = True
            stack += [(a, m), (m, b)]
    return [(float(x), float(y)) for x, y in p[keep]]


def _grid(frame: np.ndarray, cx: int) -> np.ndarray:
    """Block means (rows of ROW_STEP px, columns of cx px), float32; never writes into frame."""
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if g.dtype != np.uint8:
        g = np.clip(g, 0, 255).astype(np.uint8)
    nr, nc = g.shape[0] // ROW_STEP, g.shape[1] // cx
    return cv2.resize(g[:nr * ROW_STEP, :nc * cx], (nc, nr), interpolation=cv2.INTER_AREA).astype(np.float32)


def _smooth_line(y: np.ndarray, w: int) -> np.ndarray:
    """3-point median then a w-point mean, ends extended by point reflection (keeps a tilt unbiased)."""
    n = len(y)
    if n >= 3:
        e = np.concatenate([y[:1], y, y[-1:]])
        y = np.median(np.stack([e[:-2], e[1:-1], e[2:]]), axis=0)
    w = min(w | 1, (n - 1) | 1 if n > 1 else 1)      # odd, and no longer than the line
    if w < 3:
        return y
    r = w // 2
    e = np.concatenate([2 * y[0] - y[r:0:-1], y, 2 * y[-1] - y[-2:-r - 2:-1]])
    return np.convolve(e, np.full(w, 1.0 / w), mode="valid")


def _best_path(R: np.ndarray, m: int, min_cols: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Viterbi over columns of the reward R (rows j, columns c; -inf = excluded): (columns, rows) of the
    path maximising sum R - SMOOTH_COST |dj| with |dj| <= m per column, or None if no path pays or it is
    shorter than min_cols. A path may start and stop at any column."""
    n_j, nc = R.shape
    pen = (SMOOTH_COST * np.abs(np.arange(-m, m + 1)))[:, None].astype(np.float32)
    back = np.zeros((nc, n_j), np.int8)              # dj of the predecessor; -128 = path starts here
    V = np.empty((nc, n_j), np.float32)
    pad = np.full(n_j + 2 * m, -np.inf, np.float32)
    idx = np.arange(n_j)[None, :] + np.arange(2 * m + 1)[:, None]
    prev = np.full(n_j, -np.inf, np.float32)
    for c in range(nc):
        pad[m:m + n_j] = prev
        cand = pad[idx] - pen                        # cand[d, j] = V[c-1, j + d - m] - penalty
        d = np.argmax(cand, axis=0)
        best = cand[d, np.arange(n_j)]
        start = ~(best > 0)
        back[c] = np.where(start, -128, d - m)
        prev = R[:, c] + np.where(start, 0, best)
        V[c] = prev
    c_end, j_end = np.unravel_index(int(np.argmax(V)), V.shape)
    if not np.isfinite(V[c_end, j_end]) or V[c_end, j_end] <= 0:
        return None
    js = [int(j_end)]
    c = int(c_end)
    while back[c, js[-1]] != -128:
        js.append(js[-1] + int(back[c, js[-1]]))
        c -= 1
    cs = np.arange(c, c_end + 1)
    return (cs, np.asarray(js[::-1])) if len(cs) >= min_cols else None


def detect_skin(frame: np.ndarray, prior: Sequence[tuple[float, float]] | None = None,
                settings: SkinSettings | None = None) -> Points | None:
    """Skin line of one frame ((H, W, 3) RGB or (H, W) grey uint8) as control points in full-res px with
    strictly increasing x, or None when there is none. prior: the previous frame's control points (search
    within +-band_px of it). See the module docstring."""
    st = settings or SkinSettings()
    cx = int(st.col_step_px)
    G = _grid(frame, cx)
    nr, nc = G.shape
    k_open = max(2, int(round(st.thickness_px / ROW_STEP)))
    h = max(1, EDGE_PX // ROW_STEP)
    if nr < k_open + 2 * h or nc < MIN_COLUMNS:
        return None
    G = cv2.blur(G, (3, 1))
    O = cv2.morphologyEx(G, cv2.MORPH_OPEN, np.ones((k_open, 1), np.uint8))
    C = np.zeros((nr + 1, nc), np.float32)           # C[j] = sum of O over rows < j
    np.cumsum(O, axis=0, out=C[1:])
    jj = np.arange(nr + 1)
    lo, hi = np.clip(jj - h, 0, nr), np.clip(jj + h, 0, nr)
    E = (C[hi] - C[jj]) / h - (C[jj] - C[lo]) / h    # (nr + 1, nc): boundary j, full-res y = j * ROW_STEP
    M = (C[hi] - C[lo]) / (hi - lo)[:, None]         # mean over the edge window, for the lateral gradient
    gx = np.empty_like(M)
    gx[:, 1:-1] = (M[:, 2:] - M[:, :-2]) / (2 * cx)
    gx[:, 0], gx[:, -1] = (M[:, 1] - M[:, 0]) / cx, (M[:, -1] - M[:, -2]) / cx
    with np.errstate(divide="ignore", invalid="ignore"):         # local edge slope / max_slope
        q = np.where(E > 0, gx * (h * ROW_STEP) / (st.max_slope * E), np.inf)
    E = E * np.clip(1.0 - q * q, 0.0, None)

    xc = (np.arange(nc) + 0.5) * cx
    allowed = pull = None
    top = np.zeros(nc, int)
    if prior is not None:
        p = np.asarray(prior, float).reshape(-1, 2)
        if len(p) < 2:
            return None
        py = np.interp(xc, p[:, 0], p[:, 1])                      # held flat past the ends
        cols = (xc >= p[0, 0] - st.band_px) & (xc <= p[-1, 0] + st.band_px)
        yb = jj[:, None] * ROW_STEP
        dist = np.abs(yb - py[None, :]) / st.band_px
        allowed = (dist <= 1.0) & cols[None, :]
        pull = (PRIOR_COST * dist * dist).astype(np.float32)
        top = np.clip(np.floor((py - st.band_px) / ROW_STEP).astype(int), 0, nr)
    bright = O[O > st.min_contrast]
    if bright.size == 0:
        return None
    ref = float(np.percentile(bright, 90))
    above = (C - C[top, np.arange(nc)][None, :]) * ROW_STEP       # grey * px of tissue crossed from j0
    S = E * np.exp(-np.maximum(above, 0) / (ref * ATTEN_FRAC * st.thickness_px))
    if allowed is not None:
        S = np.where(allowed, S, -np.inf)

    col_max = S.max(axis=0)
    good = col_max > st.min_contrast
    if good.sum() < MIN_COLUMNS:
        return None
    s_ref = float(np.median(col_max[good]))
    R = np.minimum(S / s_ref, 1.0) - max(ON_COST, st.min_contrast / s_ref)   # -inf where not allowed

    m = min(max(1, int(st.max_slope * cx / ROW_STEP)), 100)   # rows per column; fits back's int8
    min_cols = max(MIN_COLUMNS, 0 if prior is not None else MIN_FRACTION * nc)
    path = _best_path(R if pull is None else R - pull, m, min_cols)
    if path is None and pull is not None:
        path = _best_path(R, m, min_cols)   # moved past ~band_px / 2, where the pull outweighs any edge
    if path is None:
        return None
    cs, js = path

    # Sub-row refinement on the un-opened grid (the opening ramps up below an edge, which would bias the
    # line ~1-2 px deep): parabola through the edge strength of G around its maximum within REFINE_ROWS.
    CG = np.zeros((nr + 1, nc), np.float32)
    np.cumsum(G, axis=0, out=CG[1:])
    y = np.empty(len(cs))
    for n, (c, j) in enumerate(zip(cs, js)):
        a, b = max(j - REFINE_ROWS - 1, 0), min(j + REFINE_ROWS + 1, nr)
        r = np.arange(a, b + 1)
        e = (CG[np.minimum(r + h, nr), c] - 2 * CG[r, c] + CG[np.maximum(r - h, 0), c]) / h
        t = 1 + int(np.argmax(e[1:-1])) if len(e) > 2 else int(np.argmax(e))
        off = 0.0
        if 0 < t < len(e) - 1:
            den = e[t - 1] - 2 * e[t] + e[t + 1]
            if den < 0:
                off = float(np.clip(0.5 * (e[t - 1] - e[t + 1]) / den, -0.5, 0.5))
        y[n] = (a + t + off) * ROW_STEP
    y = _smooth_line(y, int(round(st.smooth_px / cx)))
    pts = simplify(np.column_stack([xc[cs], y]), st.tol_px)
    return [(round(px, 2), round(py, 2)) for px, py in pts]


def track_skin(get_frame: Callable[[int], np.ndarray], ks: Iterable[int], seed: Sequence | None = None,
               settings: SkinSettings | None = None, progress: Callable[[int, int], None] | None = None,
               cancel: Callable[[], bool] | None = None, lost: list[int] | None = None) -> dict[int, Points]:
    """Detect the frames ks in order, each seeded by the previous result. seed = the line of the frame just
    before ks[0] in tracking order (None: ks[0] is detected unseeded). A frame whose detection fails gets
    the previous frame's line, and failures before the first success get that first line, so the result
    has no holes: every frame processed, or {} if none succeeded and there was no seed. Stops early,
    returning the frames done so far, when cancel() returns True. lost (a list) receives every frame whose
    own detection failed, i.e. whose line is a copy of a neighbour's."""
    ks = [int(k) for k in ks]
    out: dict[int, Points] = {}
    last = None if seed is None else [(float(x), float(y)) for x, y in seed]
    waiting: list[int] = []                # leading failures with nothing to carry yet
    for n, k in enumerate(ks):
        if cancel is not None and cancel():
            break
        found = detect_skin(get_frame(k), prior=last, settings=settings)
        if found is None and lost is not None:
            lost.append(k)
        last = found if found is not None else last
        if last is None:
            waiting.append(k)
        else:
            out[k] = list(last)
            for w in waiting:
                out[w] = list(last)
            waiting.clear()
        if progress is not None:
            progress(n + 1, len(ks))
    return out


def retrack_plan(pinned: Iterable[int], n: int, changed: int | None = None) -> list[tuple[int | None, list[int]]]:
    """Segments (seed_frame, frames to detect in ascending order) of "edits re-seed tracking" for frames
    [0, n): forward only, so an edit never changes an earlier frame.

    Frames before the first pin (all of them without pins) are tracked from frame 0, unseeded: (None, [...]).
    Frames after pin p up to the next pin (or n) are tracked from p. Pinned frames are never in a frame list.
    changed = a frame just pinned or edited: only the segment seeded by it. changed = an unpinned frame
    (just reset to auto): that frame up to the next pin, seeded by frame changed - 1 as it now is (which
    need not be pinned; None for frame 0)."""
    pins = sorted({int(p) for p in pinned if 0 <= int(p) < n})
    plan: list[tuple[int | None, list[int]]] = [(None, list(range(pins[0] if pins else n)))]
    for p, q in zip(pins, pins[1:] + [n]):
        plan.append((p, list(range(p + 1, q))))
    plan = [(s, f) for s, f in plan if f]
    if changed is None:
        return plan
    changed = int(changed)
    if changed in pins:
        return [(s, f) for s, f in plan if s == changed]
    if not 0 <= changed < n:
        return []
    stop = next((p for p in pins if p > changed), n)
    return [(changed - 1 if changed > 0 else None, list(range(changed, stop)))]
