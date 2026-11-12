# pigMotion

Fuse feature tracks from ultrasound videos taken at several probe rotation
angles into one 3D respiratory-motion trajectory.

Geometry: depth (image down) is world +z in every video. Video *i* at angle θᵢ
has its image-right axis along aᵢ = (cos θᵢ, sin θᵢ) in world x–y
(`flip_y` → (cos θᵢ, −sin θᵢ)). The +x label on the reference (≈0°) video sets
the sign of image-right for all videos. Videos are time-aligned by a
user-picked start frame and cropped to a common length L.

```
~/.venvs/pigMotion/bin/python -m pip install -e .        # optional
~/.venvs/pigMotion/bin/python -m pytest -m "not slow"    # fast suite (~1 min, GUI tests run offscreen)
~/.venvs/pigMotion/bin/python -m pytest                   # + full frame-hash check of every example video
```

## Usage

```
~/.venvs/pigMotion/bin/python -m pigmotion                  # reopens the last session (or empty)
~/.venvs/pigMotion/bin/python -m pigmotion --demo           # ./angular_videos at 20°; reopens the demo session
                                                            # if it exists (File → Start demo over… resets it)
~/.venvs/pigMotion/bin/python -m pigmotion my.session.json  # open a session
~/.venvs/pigMotion/bin/python -m pigmotion --new            # start empty
```

The window is a 7-step wizard; the stepper at the top shows where you are and
lets you jump back (or forward to any unlocked step). Each step has a one-line
instruction and Back / Next buttons.

1. **Import** — drag videos in or *Add videos…*. Angles: fixed spacing, from
   leading filename numbers (`020_….mp4` → 20°), or custom (double-click the
   Angle cell). Filename angles are used only if all are unique and in
   [0, 360). Adding or removing a video never changes the angle of another
   video (a new one gets its filename angle if free, else the largest angle +
   spacing); only explicitly re-applying a spacing or "from file names" does,
   and that asks first if videos with picks would move. Warnings appear when
   two videos share an axis (mod 180°) or no video is near 0°. Set the click stride here or later. Missing/unreadable
   files are flagged: select the row, then *Locate…* or *Remove from session*.
2. **Sync start** — scrub each video (filmstrip, play, frame step) and press
   *Mark first inhalation frame*. Marked videos join the synced timeline at
   the bottom, slid so every start frame sits on one vertical line; click a
   row to re-pick it.
3. **End of slice** — either pick each video's last exhalation frame, or crop
   all to the shortest remaining run. Either way every slice is cropped to the
   common length L (shown with the limiting video; kept region outlined).
4. **Click** — click the feature's centre of mass; the next required frame
   (every *stride* frames plus the last) follows automatically, video by video.
   Drag a point to adjust. A dashed yellow ghost shows the previous click. The
   side panel shows progress, the live fused x/y/z (px; x/y need ≥2 angles)
   and per-video pick-noise RMS (lateral needs ≥3 videos, depth ≥2). After a
   stride change, clicks off the new grid are counted (they still shape the
   interpolation) and can be deleted.
   **Hold-to-track:** press on the feature and keep the button down (> 0.25 s);
   the required frames of the current video then advance at the *Hold* rate
   (1–30 fps, remembered) while you follow the feature with the cursor. The press
   position is the pick for the frame shown when the hold began; every later
   frame is shown for 1/rate s and records the cursor position **at the end of
   that dwell**, just before advancing (so you have the whole dwell to settle).
   Existing clicks on those frames are overwritten. The run never advances past
   a frame that is not on screen (it slows down instead), pauses while the cursor
   is off the image, and stops at the last required frame of the video. Release
   to stop (the view stays on the next unrecorded frame); Esc cancels and
   restores; ⌘/Ctrl+Z undoes the whole hold in one step. Pressing on an existing
   point still drags it. The session is saved at most once a second during a
   run and always on release.
5. **Orientation** — on the ≈0° reference frame click the badge on the side
   that is +x; tick *Flip y handedness* if the probe angles increase clockwise
   seen from above. Required before export.
6. **Scale** — click two points on the depth scale bar (drag to refine, Shift
   keeps it vertical, the loupe magnifies), enter the distance in cm or mm.
   Further clicks never reset the points (use *Clear points*). A scale outside
   0.03–1 mm/px is flagged. Optional: without it only px columns are exported.
7. **Results** — table, trajectory plots, residuals, *Export CSV…* (writes
   `name.csv` + `name.json`, see `pigmotion.export`) and *Copy to clipboard*
   (tab-separated). Until +x is labelled, x/y are marked provisional (*) and
   export is blocked. Exporting with incomplete videos or undetermined x/y asks
   first and lists which videos are fused.

Sessions autosave after every change (status bar shows the file; new sessions
go to the app-data folder until *File → Save session as…*). Reopening restores
the stage and all picks. Actions that would discard clicks ask first.
Theme: *View → Theme* (follow system / light / dark), or the sun/moon button;
remembered between runs.

| Key | Action |
|---|---|
| ← / → | previous / next frame (Click: previous / next required frame) |
| Shift + ← / → | ±10 |
| Home / End | first / last frame (Click: first / last required frame of the current video) |
| Shift + Home / End | Click: first / last required frame overall |
| Space | play / pause (Sync); hold and drag to pan (Click, Scale) |
| M or Enter | mark start / end frame |
| ⌘/Ctrl + Z | undo click or drag (Click); undo the last start/end mark (Sync, End): restores that video's frame and exactly the clicks the mark discarded; refused if that video changed since or later clicks would be lost |
| N | next unclicked frame |
| Delete | remove the point on this frame |
| Press and hold (Click) | hold-to-track at the Hold rate; Esc cancels the run |
| Scroll / pinch | zoom about the cursor; right- or middle-drag pans |
| ⌘/Ctrl + Shift + D | toggle light / dark |
| F1 | shortcut list |

Screenshots of every stage in both themes: `docs/screenshots/`, regenerated by
`QT_QPA_PLATFORM=offscreen ~/.venvs/pigMotion/bin/python scripts/screenshots.py`
(drives the real app with synthetic picks; `pigmotion/gui/walkthrough.py`).

GUI code: `pigmotion/gui/` — `app.py` (entry), `mainwindow.py`, `controller.py`
(session + autosave + stage gating), `media.py` (off-thread video open and
latest-only frame decoding), `theme.py` (token dict → palette + stylesheet),
`imageview.py`, `timeline.py`, `plots.py`, `widgets.py`, `pages/` (one per step).

## Core API

All modules are GUI-free. Pixel coordinates are full-resolution image pixels,
origin top-left, x right, y down, and continuous: pixel (i, j) covers
[i, i+1) × [j, j+1), so a click on the centre of pixel i is stored as i + 0.5.
The GUI clamps points (drags, scale endpoints) to [0, W) × [0, H). `k` is a synced slice index in `[0, L)`;
video frame = `start + k`.

### `pigmotion.video`

`class VideoSource(path, cache: FrameCache | None = None, thumb_height=72, forward_window=48, backfill=8)`

- Construction decodes the whole file once (~0.3–0.5 s for 290 frames at
  1440×1080) to count decodable frames and build thumbnails. Run it off the GUI
  thread. Raises `FileNotFoundError` / `IOError`.
- Attributes: `path: Path`, `fps: float`, `width`, `height`, `frame_count`
  (frames that actually decode), `reported_frame_count` (container metadata),
  `frame_count_mismatch: bool`, `duration_s`, `seek_reliable: bool`,
  `stats: dict` (hits, seeks, seq_frames, seek_failures).
- `get_frame(i) -> np.ndarray` (H, W, 3) RGB uint8, **read-only** (shared with
  the cache; `QImage(arr.data, w, h, 3*w, QImage.Format_RGB888)` works on it,
  copy before modifying). Exact frame `i` under any access order.
  `IndexError` out of range.
- `peek_frame(i) -> np.ndarray | None` frame i only if already cached (never decodes).
- `thumbnail(i) -> np.ndarray` the stored small RGB thumbnail (no decode).
- `thumbnails(n, height=None) -> (indices (n,), images (n, h, w, 3))` evenly
  spaced, first and last frame included; no decoding (upscaled if
  `height > thumb_height`).
- `close()`; also a context manager. Thread-safe (internal lock).

`class FrameCache(max_bytes=512 MiB)`: thread-safe LRU of decoded frames shared
across sources. `DEFAULT_CACHE` is used when none is passed, so 9 open videos
hold at most 512 MiB of frames in total (~110 full-res frames). Methods:
`get`, `put`, `evict_source`, `clear`, `nbytes`.

Seeking strategy: seek with `CAP_PROP_POS_FRAMES` to `i - backfill`, decode
forward to `i` caching those frames (backwards scrubbing then hits the cache);
requests up to `forward_window` frames ahead of the reader decode forward
without seeking. Each seek is checked against the scan thumbnail of the target
frame; on a mismatch the source sets `seek_reliable = False` and from then on
reopens and decodes from frame 0 (exact but slower).

### `pigmotion.session`

`class Stage(str, Enum)`: `IMPORT, START, END, CLICK, ORIENT, SCALE, EXPORT`
(stored for resuming; not enforced).

`@dataclass VideoEntry`: `path: str`, `angle_deg: float`, `start: int | None`,
`end: int | None` (inclusive), `frame_count: int | None`, `fps: float | None`,
`clicks: dict[int, tuple[float, float]]` (k → (px, py)); property `name`.

`@dataclass ScaleCalibration`: `p1, p2: tuple[float, float] | None`, `mm: float | None`,
`video_index`, `frame` (where it was clicked, for redisplay); properties
`px_distance`, `mm_per_px` (None until complete; assumes square pixels).

`@dataclass Session`: fields `videos`, `angle_mode` ("fixed" | "filename" |
"custom"), `spacing_deg`, `use_end_frames=False`, `stride=1`,
`x_positive: "right" | "left" | None`, `flip_y=False`, `scale`, `stage`.

Construction and angles
- `Session.from_paths(paths, spacing_deg=None)`: absolute paths, sorted by
  leading filename number then name. If every filename has a leading number,
  angles come from the filenames (spacing inferred if uniform); otherwise
  angle_i = i·spacing with default spacing 180/N.
- `add_videos(paths) -> list[int]` (duplicates skipped, sorted order, picks and
  existing angles kept; new: free filename angle, else max angle + spacing;
  `scale.video_index` follows its video), `remove_video(i) -> int` (clicks
  removed; others keep their angles). `angle_mode` drops to "custom" when the
  angles no longer follow it. `angles_changed_by(op)` dry-runs a re-angling.
- `set_fixed_spacing(spacing_deg)`, `apply_filename_angles() -> bool`,
  `set_angle(i, deg)`.
- `set_video_info(i, frame_count, fps) -> int`: call after opening each
  `VideoSource` (slice logic needs `frame_count`). Returns clicks removed.

Orientation
- `reference_video_index() -> int | None`: video with angle closest to 0°;
  label +x there.
- `x_sign -> ±1` (+1 when `x_positive` is "right" or unset), `lateral_axis(i) -> (cx, cy)`.

Frames and slices (setters validate and raise `ValueError`; return clicks removed)
- `set_start(i, frame | None) -> int`, `set_end(i, frame | None) -> int`,
  `set_use_end_frames(bool) -> int`, `set_stride(n)`.
- `available_length(i)`: `end - start + 1` if `use_end_frames` else
  `frame_count - start`; `None` if undetermined.
- `common_length() -> int | None`: L = min of `available_length`, None until all
  are determined. `limiting_videos() -> list[int]`.
- `video_frame(i, k) -> int` = start + k.
- `required_indices() -> list[int]`: 0, stride, 2·stride, … plus L−1.

Clicks and progress
- `set_click(i, k, px, py)` (`IndexError` if k ∉ [0, L)), `remove_click(i, k) -> bool`,
  `clear_clicks(i=None) -> int`.
- `missing_clicks(i) -> list[int]`, `is_video_complete(i)`,
  `complete_videos() -> list[int]`, `next_missing(i, after=-1) -> int | None`
  (wraps), `click_progress() -> (done, total)` over required indices.
- `problems() -> list[str]`: what is still missing before export.

Invalidation rules
- Changing a start frame clears that video's clicks.
- Anything that shrinks L (end change, enabling ends, a later start) drops
  clicks with k ≥ L in every video. Clicks with k < L stay (their frame is unchanged).
- Changing the stride clears nothing; off-stride clicks are kept and used as
  interpolation knots.
- Dry runs for confirmation dialogs: `clicks_cleared_by_start(i, frame)`,
  `clicks_cleared_by_length(i=None, end=None, use_end_frames=None)`.

Persistence
- `save(path)`: atomic JSON (`version: 1`). Each video stores its absolute path
  and a path relative to the session file.
- `Session.load(path)`: missing absolute paths fall back to the relative path.
  `ValueError` for newer versions. `missing_files() -> list[int]`.
- `to_dict(base_dir=None)`, `Session.from_dict(d, base_dir=None)`.

### `pigmotion.fusion`

- `interpolate_track(clicks, L) -> (L, 2)`: linear between all clicks in
  range, NaN outside [first, last] click.
- `fuse_session(session, include_incomplete=False, min_angle_sep_deg=1.0) -> FusionResult`:
  only videos with every required index clicked contribute (unless
  `include_incomplete`). fps = median of the videos' fps. Raises `ValueError`
  if L is undetermined.
- `fuse(tracks (V, L, 2), angles_deg, *, x_sign=1, flip_y=False, fps=30.0, mm_per_px=None, min_angle_sep_deg=1.0, names=None) -> FusionResult`:
  NaN means no data. A video contributes at k if it has data at k and at 0.
  - uᵢ = x_sign·(pxᵢ(k) − pxᵢ(0)), wᵢ = pyᵢ(k) − pyᵢ(0).
  - z = mean of wᵢ; (x, y) = least squares of uᵢ = aᵢ·(x, y) per k.
  - Undetermined → NaN: no data at k → x, y, z NaN. Axes spanning less than
    `min_angle_sep_deg` (one video, or e.g. 0° and 180°) → x only if that axis
    is the x axis, y only if it is the y axis, otherwise x and y NaN; z still set.
- `lateral_axes(angles_deg, flip_y) -> (V, 2)`, `displacements(tracks, x_sign) -> (u, w)`,
  `session_tracks(session, include_incomplete=False) -> (V, L, 2)`.

`@dataclass FusionResult`: `frames (L,)`, `t_s (L,)` = k/fps, `xyz_px (L, 3)`,
`xyz_mm (L, 3) | None`, `mm_per_px`, `fps`, `angles_deg (V,)`, `used (V,) bool`,
`tracks_px (V, L, 2)`, `u_px`, `w_px (V, L)`, `lateral_residual_px (V, L)`
(uᵢ − aᵢ·(x, y)), `depth_deviation_px (V, L)` (wᵢ − z), `lateral_rms_px`,
`depth_rms_px (V,)` (NaN for unused videos), `overall_lateral_rms_px`,
`overall_depth_rms_px`, `n_views (L,)`, `x_sign`, `flip_y`, `names`;
`length`, `summary() -> dict`. Lateral residuals are 0 by construction with
≤ 2 views (n − 2 degrees of freedom), so they only measure pick noise with ≥ 3 views.

### `pigmotion.export`

- `export(session, result, csv_path) -> (csv_path, json_path)`: writes
  `name.csv` and `name.json` (both atomic).
- `write_csv(result, path)`: columns `frame, t_s, x_px, y_px, z_px` plus
  `x_mm, y_mm, z_mm` when a scale is set; NaN → empty cell.
- `write_metadata_json(session, result, path)`: per-video name, path, angle,
  start/end, clicks, used flag; L, stride, required indices, fps; sign
  conventions; scale; residual summary; and the full `session` dict, so
  `fuse_session(Session.from_dict(d["session"]))` reproduces the trajectory.
