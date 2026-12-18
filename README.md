# pigMotion

Two workflows on ultrasound videos taken at several probe rotation angles:
**motion** fuses feature tracks into one 3D respiratory-motion trajectory;
**surface** maps the skin surface over the breath and writes a two-speed
sound-speed volume for a ray tracer (see *Surface workflow* below).

Geometry: depth (image down) is world +z in every video. Video *i* at angle θᵢ
has its image-right axis along aᵢ = (cos θᵢ, sin θᵢ) in world x–y
(`flip_y` → (cos θᵢ, −sin θᵢ); components exchanged when the 0° image lies along y, `ref_axis`). The
image-right label on the reference (≈0°) video sets
the sign of image-right for all videos. Videos are time-aligned by a
user-picked start frame and cropped to a common length L (the longest marked
breath when end frames are picked, else the shortest remaining run).

```
~/.venvs/pigMotion/bin/python -m pip install -e .        # optional
~/.venvs/pigMotion/bin/python -m pytest -m "not slow"    # fast suite (~3 min, GUI tests run offscreen)
~/.venvs/pigMotion/bin/python -m pytest                   # + full frame-hash check of every example video
```

## Usage

```
~/.venvs/pigMotion/bin/python -m pigmotion                  # reopens the last session (or empty)
~/.venvs/pigMotion/bin/python -m pigmotion --demo           # ./angular_videos at 20°; reopens the demo session
                                                            # if it exists (File → Start demo over… resets it)
~/.venvs/pigMotion/bin/python -m pigmotion my.session.json  # open a session (motion or surface: the file says)
~/.venvs/pigMotion/bin/python -m pigmotion --new            # start empty
~/.venvs/pigMotion/bin/python -m pigmotion --new --surface  # start an empty surface session (--surface alone: same)
~/.venvs/pigMotion/bin/python -m pigmotion --demo --surface # ./angular_videos as a surface session; its own
                                                            # autosave (demo-surface.session.json)
```

A session is one workflow, **motion** or **surface**, stored in its file. *File → New motion session* (⌘/Ctrl+N) /
*New surface session* start one; opening a file switches the stepper to that file's workflow. The badge left
of the step counter and the window title say which is open. The motion steps follow; the surface steps are in
*Surface workflow*.

The window is an 8-step wizard; the stepper at the top shows where you are and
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
   all to the shortest remaining run. With picked ends the common length is the
   **longest** marked breath, L = max(end − start + 1): videos with a shorter
   breath keep playing past their end mark (dashed line), and where a video's
   file runs out (start + k ≥ frame count) its remaining frames are **no data**
   (not required, excluded from fusion, greyed in the Click track; the stack
   shows them as a dashed outline). Without end frames L = min(frame count −
   start) as before. The stack tags the video that sets L ("longest" /
   "limiting").
4. **Click** — every frame k of a video is exactly one of *clicked*, *not
   visible* (hidden) or unlabelled. Click the feature's centre of mass, or press
   **X** / *Not visible* when the feature has left this probe position's image
   plane (frame 0 is always visible: the feature is on the probe axis there, so
   X is refused on it). Either way the next required frame follows. A click on a
   hidden frame replaces the mark; Delete removes either; ⌘/Ctrl+Z undoes either.
   A hidden frame shows a "⊘ Not visible in this frame" badge.
   **Two passes.** First pass: the stride grid 0, N, 2N, … plus the video's last
   frame with data. Between consecutive labelled frames of the same kind the gap
   is filled (clicks interpolate linearly, hidden marks stay hidden). Where two
   consecutive grid frames disagree (visible → not, or back) every frame between
   them becomes required, and each needs its own label. Off-grid labels count as
   knots: two consecutive labels of different kinds more than one frame apart, with
   no grid frame between, also make the frames between required. The page stays on
   the current video until it is complete; once its grid is done, the status line
   says "Second pass: N frames around visibility changes" and the page walks
   those frames. The frame track under the progress bar shows the current video:
   clicks (full ticks), hidden marks (short ticks with an ×), the filled /
   interpolated state as a band, required frames still missing (small hollow
   ticks), no data (hatched grey); click it to jump. Progress is labelled /
   required with each video's own (growing) required set; the *Videos* table's
   *Done* row ticks a video when it is complete. Switch video any time by
   clicking its column (cell or header) in the *Videos* table. Drag a point to
   adjust. A dashed yellow ghost shows the previous click. The side panel shows the
   live fused x/y/z (px; bridged frames dashed) and per-video fit residual RMS
   (lateral, depth). After a stride change, labels the new required set does not
   include are counted as off-grid (they still shape the trajectory) and can be
   deleted.
   **Hold-to-track:** press on the feature and keep the button down (> 0.25 s);
   the required frames of the current video then advance at the *Hold* rate
   (1–30 fps, remembered) while you follow the feature with the cursor. The press
   position is the pick for the frame shown when the hold began; every later
   frame is shown for 1/rate s and records the cursor position **at the end of
   that dwell**, just before advancing (so you have the whole dwell to settle).
   Existing clicks and not-visible marks on those frames are overwritten (a hold
   records clicks only; it walks the video's required frames, re-reading them
   after every record, so it can run into newly required transition frames). The
   run never advances past
   a frame that is not on screen (it slows down instead), pauses while the cursor
   is off the image, and stops at the last required frame of the video. Release
   to stop (the view stays on the next unrecorded frame; if the run reached the
   last frame, release moves on like a click); Esc cancels and
   restores; ⌘/Ctrl+Z undoes the whole hold in one step. Pressing on an existing
   point still drags it. The session is saved at most once a second during a
   run and always on release.
5. **Orientation** — two answers name x and y as your own lab axes. (1) The right
   side of the ≈0° image points along +x, −x, +y or −y. (2) The right side of the
   image closest to 90° points toward + or − the other axis (at an angle other
   than 90° it only leans that way; any video off 0° settles it). Use the buttons
   or click a badge on the image; *Showing* switches between the two images.
   The two answers are independent: changing one never changes the other. Both are required before
   export (the second only when some video is off the 0° line); it has no default.
6. **Scale** — click two points on the depth scale bar (drag to refine, Shift
   keeps it vertical, the loupe magnifies), enter the distance in cm or mm.
   Further clicks never reset the points (use *Clear points*). A scale outside
   0.03–1 mm/px is flagged. Optional: without it only px columns are exported.
7. **Width** (optional) — on each video's first slice (frame 0: the feature is
   on the probe axis and visible everywhere) click the feature's left and right
   edges; the same two-point interaction as Scale (drag to refine, loupe, a
   third click never resets; *Clear* restarts). Only the image-x separation is
   used; the bracket shows it in px and mm. The list on the right shows every
   video's width and jumps between them; after a measurement the next unmeasured
   video follows. A video's width is cleared when its start frame changes, kept
   on stride changes. Results is reachable without this step (defaults are used
   and the checklist says so).
8. **Results** — table (with a *views* column), *Plots* and *3D* tabs, fit
   residuals, *Smoothing* slider and *Slice thickness*, *Export CSV…* (writes
   `name.csv` + `name.json`, see `pigmotion.export`) and *Copy to clipboard*
   (tab-separated). Until the orientation is labelled, x/y are marked provisional (*) and
   export is blocked. Exporting with incomplete videos or bridged frames asks
   first and lists which videos are fused. Selecting a table row moves the
   current-frame marker in the plots and the 3D view (and the 3D frame slider
   selects the row).
   **3D tab:** orthographic view of the trajectory (mm, or px without a scale),
   +z (deeper) drawn downward. Drag rotates (azimuth about z, elevation clamped
   to ±89°), scroll / pinch zooms, double-click resets. Faint grids and the
   path's shadows on the three back planes help read depth; the origin (frame
   0) is a hollow dot; bridged stretches are dashed. Play/pause loops at
   0.25×–2× real time (from fps) with a fading trail; the slider scrubs. The
   loop wraps from the last frame to frame 1 (the last frame is frame 0), so
   playback has no jump or pause at the seam.
   *Probe planes* shows each video's image plane through the z axis, highlighting
   the planes that see the feature at the current frame. Playback stops when
   the tab or page is hidden.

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
| N | next unlabelled required frame (current video first, then the following videos) |
| X | Click: feature not visible on this frame; the next frame follows (not on frame 0) |
| Delete | remove the point or not-visible mark on this frame |
| Press and hold (Click) | hold-to-track at the Hold rate; Esc cancels the run |
| Scroll / pinch | zoom about the cursor; right- or middle-drag pans |
| ⌘/Ctrl + Shift + D | toggle light / dark |
| F1 | shortcut list |

### Surface workflow

Same videos, same Import / Sync start / End of slice / Orientation / Scale pages (Import has no click stride;
Scale is required: the volume is in mm). Steps: Import, Sync start, End of slice, **Segment**, **Origin**,
Orientation, Scale, **Volume**. Origin, Orientation and Scale can be done any time once the videos are loaded;
Segment and Volume need the synced length L. One skin line per synced frame k of every video; one time step
of the output per k.

4. **Segment** — *Detect this video* / *Detect all videos* tracks the skin line through the breath on a worker
   thread (progress bar, *Cancel* keeps what was found; a few seconds per video). Nothing is detected until asked.
   The line is drawn over the frame, cyan when auto-detected, yellow when hand-edited, with its control
   points as handles: drag a handle (it stays between its neighbours); click on the line to add a handle;
   click beyond either end to extend it; click a handle and press Delete to remove it (a line keeps 2).
   *Clear line* empties the frame: then click the skin point by point (the line exists from the 2nd click).
   **Edits re-seed tracking, forward only:** a hand-edited frame is pinned (never re-detected) and, on mouse
   release, the frames after it up to the next pinned frame are detected again starting from it; frames
   before it never change. *Reset to auto* unpins the frame and re-detects it and the frames after it, up to
   the next pinned frame, starting from the line of the frame before it as that is now (frame 0: unseeded);
   again nothing earlier changes. *Detect* again re-tracks every unpinned frame (and is not undoable).
   ⌘/Ctrl+Z restores: the edited frame's line and pin and every line its re-track overwrote come back
   exactly, without detecting anything. While a handle is held, keys (arrows, N, Space, undo) are ignored.
   If a job stops with an error, the error stays under the Detect buttons until the next job. Review by playing
   (Space) or scrubbing the frame track: band = has a line, tick with a diamond = pinned, stripe along the
   bottom = no line yet, red dot = tracking lost there (the detector found nothing and the frame repeats the
   previous line; listed in the status bar after the job, remembered until the app closes), hatched = no data.
   The *Videos* list shows lines done and pins per video. *Detector settings*: search band (± px around the
   previous frame's line), minimum contrast, "ignore thinner than"; *Re-detect this video* applies them.
   *Show beam cone* draws the rotation axis and the rim rays (needs origin, scale and aperture).
   The session is saved at most once a second while a job runs or while editing, and when a job ends;
   opening or creating another session, and closing, write what is pending first.
5. **Origin** — click the volume origin on the probe's central depth axis; drag to refine (Shift keeps the
   column), or type the column / depth row. One origin (the same pixel) serves every video: its column is the
   image column of the rotation axis, so pick another video in the list and check the dashed axis runs down
   the middle of each sector. Once set, a stray click never moves it (*Clear origin*). Shown: "mm below skin"
   on the axis for the frame displayed (slider), the skin line, and with a scale the array arc (radius =
   depth toward the transducer; usually above the image: *Show array* zooms out) and the rim rays.
6. **Orientation**, 7. **Scale** — as above.
8. **Volume** — speeds above (water) and below (tissue) the skin, voxel size, lateral half-width (*auto* = the
   measured skin radius; wider: the surface continues at its edge height), array radius = depth toward the
   transducer (142 mm; lowering it below half the aperture lowers the aperture, and says so), extent past the
   origin, aperture diameter (*none* = no ray check). The surface is rebuilt in the background after every
   change (not for the two speeds: they are scalars of the result). The size is estimated first: above 2 GB
   of height maps (time steps × nx × ny × 5 bytes) nothing is built and the export is blocked until the voxel
   size goes up or the half-width down. The Tensor line gives shape, grid extents (voxel centres) and bytes.
   Checklist: what blocks the export (links to the step); the ray check, naming its cause (cone outside the
   measured footprint with the worst margin and its slice / axis not covered: no skin line within H mm of it /
   skin above the array rim); the cone meeting the skin outside the box (the ray check can pass while the
   box is too narrow: "enter a lateral half-width of at least X mm"); disagreement between videos about the
   skin height on the axis (> 1 mm); time steps with fewer videos; the largest azimuth gap between
   neighbouring skin lines (a warning above 60° or with one video: the surface is interpolated across it);
   edge-held width. Views, for the time step on the slider (Space plays):
   *Height map*: seen from the array looking along +z, +x right and +y up; colour = skin z; hatched = beyond
   the measured skin; ring = where the cone's rim meets the skin, red where that is outside the measured skin
   (the caption says when part of it is outside the box); each N° label is at that video's image-right end.
   *Cross-section*: the two speeds as fills in the vertical plane through the axis, z down; the slider is the
   azimuth (0–359°) of the plot's right-hand side; the picker cuts along a video's image plane with that
   video's image-right on the right, as on the Segment page, and the ends are then captioned image-left /
   image-right. *3D*: the same scene as a mesh with the cone, by default from the array side; its view
   straight down from the array is the height map (drag rotates, scroll zooms, double-click resets).
   *Export…* writes `name.npz` + `name.json` (`pigmotion.surface.save_surface`); if they exist it says that
   both are replaced. *Also write tensors* adds `name_tensors/sound_speed_<k>.npy` for all steps, the current
   one or every Nth (size shown first; asks above 1 GB; asks before replacing the tensor files of an earlier
   export, and removes only those). Blocked until nothing is missing; warnings ask first. *Cancel* keeps the
   tensors written so far and says the folder is incomplete; closing the window during an export asks, and
   a stopped export (closing, or another session opened) removes the tensors it wrote.

| Key (Segment) | Action |
|---|---|
| ← / →, Shift + ← / →, Home / End | previous / next slice frame, ±10, first / last |
| Space | play / pause the breath with the line overlaid (a click also pauses) |
| N | next frame without a skin line (this video, then the next ones) |
| Delete | remove the selected handle |
| ⌘/Ctrl + Z | undo the last hand edit |
| Scroll / pinch, right- or middle-drag | zoom, pan (Space is play here, not pan) |

Origin: ← / → step the displayed slice. Volume: ← / →, Shift, Home / End step the time step; Space plays.

Screenshots of every stage in both themes: `docs/screenshots/`, regenerated by
`QT_QPA_PLATFORM=offscreen ~/.venvs/pigMotion/bin/python scripts/screenshots.py [--only motion|surface]`
(drives the real app with synthetic picks, and for the surface series the real detector;
`pigmotion/gui/walkthrough.py`).

GUI code: `pigmotion/gui/` — `app.py` (entry), `mainwindow.py`, `controller.py`
(session + autosave + stage gating; `stages_for(workflow)` is the stepper's list), `media.py` (off-thread
video open and latest-only frame decoding), `jobs.py` (one cancellable worker thread per `Runner`: skin
tracking, surface build, export), `theme.py` (token dict → palette + stylesheet),
`imageview.py`, `timeline.py` (filmstrip, synced stack, Click and Segment frame tracks), `plots.py`, `view3d.py`
(Results 3D tab), `skinview.py` (skin line and beam overlays on images), `surfaceviews.py` (Volume's height
map, cross-section, 3D mesh), `widgets.py`, `pages/` (one per step).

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

`class Stage(str, Enum)`: `IMPORT, START, END, CLICK, ORIENT, SCALE, WIDTH, EXPORT` (motion) and
`SEGMENT, ORIGIN, VOLUME` (surface). Stored for resuming; not enforced. Which stages a workflow shows, in what
order, is the GUI's `controller.stages_for(workflow)`.

`@dataclass VideoEntry`: `path: str`, `angle_deg: float`, `start: int | None`,
`end: int | None` (inclusive), `frame_count: int | None`, `fps: float | None`,
`clicks: dict[int, tuple[float, float]]` (k → (px, py)), `hidden: set[int]`
(k marked not visible; disjoint from `clicks`, never 0), `width` (two edge
points on slice 0, or None), `profiles: dict[int, list[(px, py)]]` (surface: k → skin-line control points,
strictly increasing x; the line is their linear interpolation and exists only on [x_first, x_last]),
`pinned: set[int]` (hand-edited k, ⊆ `profiles`); properties `name`, `width_px` (|Δx|).

`@dataclass ScaleCalibration`: `p1, p2: tuple[float, float] | None`, `mm: float | None`,
`video_index`, `frame` (where it was clicked, for redisplay); properties
`px_distance`, `mm_per_px` (None until complete; assumes square pixels).

`@dataclass Session`: fields `videos`, `angle_mode` ("fixed" | "filename" |
"custom"), `spacing_deg`, `use_end_frames=False`, `stride=1`,
`x_positive: "right" | "left" | None`, `flip_y=False`, `ref_axis="x"`, `perp_labelled=True` (the GUI starts
new sessions with False until the second orientation question is answered), `scale`, `stage`,
`smoothing` (λ in s⁴, default 1e-3), `slice_mm` (default 3), `workflow` ("motion" | "surface"),
`origin: (ox, oy) | None` (px, shared by all videos: ox = image column of the rotation axis, oy = depth row
of the volume origin), `volume: VolumeSettings`, `skin: SkinSettings`.

`@dataclass VolumeSettings`: `c_above_m_s=1480` (z < skin: water standoff), `c_below_m_s=1540` (tissue),
`voxel_mm=1`, `half_width_mm=None` (None = measured skin radius), `depth_mm=142` (extent above the origin =
the array's radius of curvature), `below_mm=0` (extent past the origin), `aperture_mm=None` (None = no ray
check; must be < 2·depth_mm); `validate()` raises `ValueError`.

`@dataclass SkinSettings` (detector, `pigmotion.skin`): `band_px=40`, `smooth_px=24`, `min_contrast=12`,
`col_step_px=6`, `thickness_px=36`, `max_slope=1`, `tol_px=1`; `validate()`.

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
  the first orientation label is made there.
- `x_sign -> ±1` (+1 when `x_positive` is "right" or unset), `lateral_axis(i) -> (cx, cy)`.
- Image-right of a video at angle θ points along x_sign·(cos θ·e_ref + s·sin θ·e_other), s = −1 with
  `flip_y`, e_ref = the `ref_axis` unit vector. The GUI sets the three fields from two labels:
  `set_right_sides(right_0, right_perp=None, perp_angle_deg=90)` with values "+x" | "-x" | "+y" | "-y";
  `right_side(angle_deg) -> str | None` reads them back (along `ref_axis` at 0°/180°, else the side of the
  other axis the image leans to); `perpendicular_video_index()` = the video closest to 90°.
  `handedness_text()`: the labels fix the handedness of (x, y, z) only together with the probe's turning
  sense, which the software is not told.

Frames and slices (setters validate and raise `ValueError`; return clicks removed)
- `set_start(i, frame | None) -> int`, `set_end(i, frame | None) -> int`,
  `set_use_end_frames(bool) -> int`, `set_stride(n)`.
- `available_length(i)`: `end - start + 1` if `use_end_frames` else
  `frame_count - start`; `None` if undetermined.
- `common_length() -> int | None`: L = max of `available_length` with end
  frames (longest marked breath), min without; None until all are determined.
  `limiting_videos() -> list[int]`: the videos whose length equals L.
- `data_length(i)`: slice indices [0, n) that exist in video i's file
  (min(L, frame_count − start)); k ≥ n is no data.
- `video_frame(i, k) -> int` = start + k.
- `grid_indices(i=None)`: 0, stride, 2·stride, … plus the last frame, over
  [0, L) or video i's data.
- `required_indices(i=None)`: without i the grid over [0, L); with i the
  two-pass set (docstring: grid ∪ transition cells between disagreeing grid
  frames ∪ gaps between disagreeing consecutive labels with no grid frame
  between).
- `resolved_states(i)`: per k in [0, L) a position (x, y) (clicked or
  interpolated), `HIDDEN`, `UNKNOWN` or `NO_DATA`.
- `frames_without_position(videos=None)`, `second_pass(i)` (missing frames once
  the grid is labelled).

Clicks and progress
- `set_click(i, k, px, py)` (clears a hidden mark), `set_hidden(i, k)` (clears a
  click; `ValueError` for k = 0); both `IndexError` if k ∉ [0, data_length(i)).
  `remove_click`, `remove_hidden`, `get_mark(i, k) -> (x, y) | HIDDEN | None`,
  `set_mark(i, k, m)`, `marks(i)`, `clear_clicks(i=None) -> int` (both kinds).
- `is_frame_done(i, k)`: clicked or hidden; `missing_clicks`, `is_video_complete`,
  `click_progress` and the Click page's advance all go through it.
- `missing_clicks(i) -> list[int]`, `is_video_complete(i)`,
  `complete_videos() -> list[int]`, `next_missing(i, after=-1) -> int | None`
  (wraps, so the second pass follows the grid), `next_missing_pick(i, after=-1)
  -> (video, k) | None` (video i first, then the following videos, wrapping),
  `click_progress() -> (done, total)` summed over each video's required set.
- Feature width: `set_width(i, p1, p2)`, `measured_widths()`,
  `feature_width_px_at(angle)` (measured widths interpolated over angle with
  period 180°, linearly between the nearest measured angles; one measured
  video → constant; none → 5 mm), `half_extent_px(i)` = h_i (below).
- `problems() -> list[str]`: what is still missing before export. Workflow "surface": start/end frames,
  frames without a skin line, origin, orientation, scale, invalid volume settings (clicks and widths play no part).

Skin lines (workflow "surface")
- `set_profile(i, k, points, pinned=False)` (≥ 2 points, stored sorted by x; `pinned=True` marks it
  hand-edited, False unpins; `IndexError` past the video's data, `ValueError` for bad points),
  `get_profile(i, k)`, `remove_profile(i, k)` (also unpins), `clear_profiles(i=None, keep_pinned=False) -> int`.
- `unsegmented(i)` (k in [0, data_length(i)) without a line), `is_segmented(i)`, `segmented_videos()`,
  `segment_progress() -> (lines, frames)`.
- `set_origin((ox, oy) | None)`.

Invalidation rules
- Clicks and hidden marks follow the same rules. Changing a start frame clears
  that video's labels and its feature width.
- Anything that shrinks L or a video's data (end change, enabling ends, a later
  start, a shorter decoded file) drops labels with k ≥ data_length(i). Labels with
  smaller k stay (their frame is unchanged). The dry runs count both kinds.
- Changing the stride clears nothing; off-stride labels are kept and used as
  knots.
- Dry runs for confirmation dialogs: `clicks_cleared_by_start(i, frame)`,
  `clicks_cleared_by_length(i=None, end=None, use_end_frames=None)`.
- Skin lines follow the same rules (a new start clears that video's lines; lines with k ≥ data_length(i) are
  dropped). The "removed" counts and the dry runs include pinned lines (user work), not auto-detected ones
  (re-trackable).

Persistence
- `save(path)`: atomic JSON. A motion session is written as `version: 2` (so older builds keep opening it;
  the surface keys it also carries are ignored by them), a surface session as `version: 3`. 2 added
  per-video `hidden` and `width`, and `smoothing`, `slice_mm`; 3 adds `workflow`, per-video `profiles` and
  `pinned`, `origin`, `volume`, `skin`. Older files load with none / defaults, workflow "motion". Each
  video stores its absolute path and a path relative to the session file.
- `Session.load(path)`: missing absolute paths fall back to the relative path.
  `ValueError` for newer versions. `missing_files() -> list[int]`.
- `to_dict(base_dir=None)`, `Session.from_dict(d, base_dir=None)`.

### `pigmotion.fusion`

Smoothed whole-breath fit. Per video i: lateral axis aᵢ = (cos θᵢ, sin θᵢ)
(`flip_y` → (cos θᵢ, −sin θᵢ); `ref_axis="y"` exchanges the two components), in-plane normal nᵢ = aᵢ
rotated by +90°;
V_k = videos whose resolved state at k is a position (clicked or
interpolated); uᵢₖ = x_sign·(pxᵢ(k) − pxᵢ(0)), wᵢₖ = pyᵢ(k) − pyᵢ(0).

    x/y:  min over p_k = (x_k, y_k), p_0 = p_{L−1} = 0 (eliminated, not weights)
          Σ_k Σ_{i∈V_k} (aᵢ·p_k − uᵢₖ)²  +  Σ_k Σ_{i∈V_k} μᵢ max(0, |nᵢ·p_k| − hᵢ)²  +  λ Σ_j |p_{j+1} − 2p_j + p_{j−1}|²
    z:    min Σ_k Σ_{i∈V_k} (z_k − wᵢₖ)²  +  λ Σ_j (z_{j+1} − 2z_j + z_{j−1})²,   z_0 = z_{L−1} = 0

- **Closed loop (always on).** The breath is a cycle: frame L−1 is frame 0.
  The unknowns are N = L−1 distinct points 0..L−2 with index L−1 ≡ 0, so the
  free unknowns are frames 1..L−2. The smoothness sum has one stencil per
  cycle point, N in all, indices mod N:
  centres j = 1..L−3 as before; centre L−2: (p_{L−3}, p_{L−2}, p_{L−1} = p_0);
  centre 0 (the seam, same as centre L−1): (p_{L−2}, p_0, p_1). The open fit
  had centres 1..L−2 with p_{L−1} free; the closed one adds the seam stencil, so
  velocity joins across the wrap. Still a sum of squared second differences on
  a uniform grid, so λ = smoothing·fps⁴ stays frame-rate independent. All
  clicks up to L−1 stay in the objective as data, including clicks at L−1 off
  the origin (a video with a shorter breath still at rest there): they only touch
  the fixed p_0, so the constraint wins and the smoothness term spreads the
  mismatch over the frames near the end and the start. Per-video residual RMS
  is reported on the closed fit, so it includes that mismatch near the seam, by
  design; σ is measured on the open fit instead (below), because the mismatch is
  not pick noise. Frame L−1 is never "bridged" (it is pinned); gaps on either
  side of the seam are bridged through it. With λ = 0 the frames decouple and
  the last frame is simply 0.
- **Closure gap** (QA): where the open fit (centres 1..L−2, p_{L−1} free, same
  λ and μ) would end, per axis and as a distance (px, mm). The Results checklist
  warns above 1 mm (5 px without a scale) and names the video whose own
  last-frame click is farthest from its frame-0 click (`last_offset_px`).

- **λ** = `smoothing` · fps⁴, `smoothing` in s⁴ (session, default 1e-3; the
  Results slider is log scale 1e-6–1). Writing the objective as integrals over
  time (∫ data dt + λ_c ∫|p''|² dt) and discretising gives λ = λ_c·fps⁴, so one
  value smooths the same in seconds at any frame rate (cutoff ≈
  (n_views/λ_c)^¼ / 2π Hz; 1e-3 → ≈ 0.9 Hz with one view). The smoothing
  itself costs under 2 % of a breath's amplitude at 1e-3 (with μ = 0) while
  cutting pick noise 2–5×.
- **Dead zone (in-plane term).** A video that sees the feature has it within
  hᵢ of its image plane, so the term is zero while |nᵢ·p_k| ≤ hᵢ and
  μᵢ (|nᵢ·p_k| − hᵢ)² beyond: convex and piecewise quadratic. Weight: μᵢ = (σ/hᵢ)²,
  clamped to [1e-4, 1] (an excess of hᵢ costs as much as one pick-noise σ in the
  data term). σ = pick noise: the lateral data-term RMS of a first pass with
  σ = 3 px, run on the **open** fit (needs ≥ 20 residuals, clamped to 0.2–20 px;
  else 3 px). The closed fit then uses the resulting μ.
- **Active-set solve.** Start from the μ = 0 fit. Each round, every seen (i, k)
  with |nᵢ·p_k| > hᵢ contributes μᵢ (nᵢ·p_k − s·hᵢ)² with s = sign(nᵢ·p_k) (a pull
  back to the zone's edge, not to the plane); the rest contribute nothing.
  Re-solve until the active set and signs repeat, at most 25 rounds
  (`PULL_MAX_ITER`). Deterministic and never raises. Typical: 0 rounds when
  everything is inside the zones, 1–2 on the demo, 5–16 for a long single-view
  stretch drifting out (more rounds with larger μ). The σ pass and the open fit
  for the closure gap run the same loop. A single-view stretch inside the zone gets
  no perpendicular information except smoothness (λ = 0: the minimum-norm, in-plane
  point); one whose smooth continuation leaves the zone is held at about hᵢ.
- **Measured** (tests/test_fusion_truth.py, smooth closed breath, 9 views, pick
  noise 3 px, mean of 6 seeds, x/y/z amplitude gain):

  | case | quadratic pull (before) | dead zone (now) |
  |---|---|---|
  | all views see it | 0.931 / 0.934 / 0.999 | 0.998 / 1.001 / 0.999 |
  | mixed visibility | 0.971 / 1.054 / 1.012 | 0.960 / 1.099 / 1.012 |
  | 12 frames unseen | 0.940 / 0.938 / 0.998 | 1.007 / 1.005 / 0.998 |

  All-views gain stays within 2 % for σ = 2, 3 and 5 px (tests/test_fusion_deadzone.py).
  Mixed visibility with noisy picks is **not** within 2 % (y +10 %, strict xfail
  in tests/test_fusion_truth.py): single-view frames have no perpendicular data
  inside the zone, and which view sees the feature depends on where it truly is.
- **hᵢ** = √((w(θᵢ + 90°)/2)² + (slice/2)²): half the feature width seen
  perpendicular to video i's plane (measured widths interpolated over angle; 5 mm
  if none measured) combined with half the slice thickness (`slice_mm`, default
  3 mm). mm → px with the scale, or 0.2 mm/px without one. Defaults: h ≈ 14.6 px.
- **Bridged** frames: no video sees the feature (V_k empty). The smoothness term
  carries the path through (cubic through gaps, including gaps across the seam,
  so it keeps the entry velocity); they are flagged (`bridged`, `n_views` = 0), drawn dashed
  and listed in the checklist. Not a blocker.
- Solved by sparse LU (scipy): each frame couples only to its two neighbours
  either side, so the cost grows with L, not L³ (≈ 25 ms at L = 1700 with four
  videos: closed fit plus the open σ pass and the open fit for the closure gap,
  active set included). With λ = 0 frame by frame (pseudo-inverse). Singular
  systems (λ = 0 and one view or gaps; an open fit whose views all share one
  plane) give the minimum-norm solution, never an exception. One view inside its
  zone gives its in-plane point u·a. μ = 0 (no dead-zone term) with λ = 0 is
  plain per-frame least squares.

- `fuse(tracks (V, L, 2), angles_deg, *, x_sign=1, flip_y=False, ref_axis="x", fps=30.0, mm_per_px=None, names=None, smoothing=1e-3, half_extent_px=None, sigma_px=None, mu=None, closed=True) -> FusionResult`:
  NaN = no position. A video has a position at k if its track is finite at k
  and at 0. `mu` overrides μ (unclamped, no first pass); `sigma_px` fixes σ.
- `fuse_session(session, include_incomplete=False, **overrides)`: only complete
  videos contribute (unless `include_incomplete`); tracks are
  `Session.resolved_states`; λ and hᵢ from the session. fps = median of the
  videos' fps. Raises `ValueError` if L is undetermined.
- `session_tracks`, `interpolate_track(clicks, L)` (clicks only), `lateral_axes`,
  `displacements`.

`@dataclass FusionResult`: `frames`, `t_s`, `xyz_px (L, 3)` (NaN only when no
video is used), `xyz_mm`, `mm_per_px`, `fps`, `angles_deg`, `used`, `tracks_px`,
`u_px`, `w_px`, `lateral_residual_px` (aᵢ·p − u) and `depth_residual_px` (z − w)
(V, L) where the video sees the feature (k ≥ 1), `lateral_rms_px`,
`depth_rms_px`, `overall_*`, `n_views`, `bridged`, `mu`, `half_extent_px`,
`sigma_px`, `sigma_measured`, `smoothing`, `method` ("smoothed-fit-dead-zone"),
`closed`, `closure_gap_px (3,)`, `last_offset_px (V, 2)` (each video's (u, w)
at L−1); `closure_gap_norm_px`, `closure_warning()`, `bridged_frames()`,
`pull_iterations` (active-set rounds); `summary()` (adds `pull_iterations`, `closed`, `closure_gap_px`/`_mm`/`_norm_px`,
`closure_warning`, `last_frame_offset_px`). `fuse(..., closed=False)` /
`fuse_session(s, closed=False)` run the open fit (tests and the gap; no UI).

### `pigmotion.export`

- `export(session, result, csv_path) -> (csv_path, json_path)`: writes
  `name.csv` and `name.json` (both atomic).
- `write_csv(result, path)`: columns `frame, t_s, x_px, y_px, z_px`, plus
  `x_mm, y_mm, z_mm` when a scale is set, then `n_views` (videos seeing the
  feature; 0 = bridged, except the pinned last row); NaN → empty cell. L rows; the
  last row is exactly 0, 0, 0 (closed loop).
- `write_metadata_json(session, result, path)` (`version: 2`): per-video name,
  path, angle, start/end, clicks, `hidden`, `required_indices`, `data_length`,
  `position_frames`, `feature_width_px`, used flag; L, stride, `grid_indices`,
  fps; `fusion` (method `smoothed-fit-dead-zone`, `smoothing_s4`, `lambda_per_frame`, `slice_mm`,
  `pull_iterations`,
  `sigma_px`, `sigma_measured`, per-video `half_extent_px` and `mu`,
  `feature_width_measured`, the formulas); sign conventions; scale; residual
  summary (incl. `bridged_frames`, the closure gap and per-video last-frame
  offsets); and the full `session` dict, so
  `fuse_session(Session.from_dict(d["session"]))` reproduces the trajectory.

### `pigmotion.skin`

Skin line of a frame = the first sustained dark-above / bright-below interface under the water standoff,
as control points (px, py) with strictly increasing x.

On a grid of `col_step_px` × 2 px block means G: O = vertical grey opening of G by `thickness_px` (text, the
probe-face arc and tick marks vanish; the upper edge of anything thicker stays put);
E[j] = mean O[j : j+h] − mean O[j−h : j] (h = 8 px) scaled by max(0, 1 − (edge slope / `max_slope`)²) (drops
the sector's side edges); A[j] = exp(−Σ O above j / (ref · ½ `thickness_px`)) fades interfaces under tissue
already crossed; S = E·A, reward = min(S / s_ref, 1) − 0.25 with s_ref the median column maximum. The line is
the Viterbi path over columns maximising Σ reward − 0.05·|Δrow|, |slope| ≤ `max_slope`, free to start and
stop anywhere (it ends where the skin meets the sector edge). Then sub-row refinement on G, a 3-column median
and a `smooth_px` mean, and Douglas–Peucker simplification to within `tol_px`. With a prior (the previous
frame's line) only rows within ±`band_px` of it are searched (the prior held flat for `band_px` past its
ends) and the reward loses 3·(distance / `band_px`)²; if that finds nothing the frame is searched once more
without the pull.

- `detect_skin(frame, prior=None, settings=None) -> points | None`: `frame` (H, W, 3) RGB or (H, W) grey
  uint8, never written. About 10–17 ms at 1440×1080.
- `track_skin(get_frame, ks, seed=None, settings=None, progress=None, cancel=None, lost=None) -> {k: points}`:
  the frames `ks` in order, each seeded by the previous result (`seed` = the line before `ks[0]`). A frame
  whose detection fails gets the previous frame's line (failures before the first success get that first
  line); `lost` (a list) receives those frames. `{}` if nothing was found and there was no seed. Returns the
  frames done so far when `cancel()` turns True.
- `retrack_plan(pinned, n, changed=None) -> [(seed_frame | None, [frames])]`: "edits re-seed tracking",
  forward only. Frames before the first pin: `(None, [0 .. p0−1])`; after pin p up to the next pin (or n):
  `(p, [p+1 ..])`; pinned frames are in no list. `changed` = a pinned (just edited) frame k: only
  `(k, [k+1 .. next pin − 1])`, so an edit never changes an earlier frame. `changed` = an unpinned frame k
  (just reset to auto): `(k − 1, [k .. next pin − 1])`, seeded by frame k − 1's line as it is now, pinned or
  not (`None` for k = 0): a reset never changes a frame before k either.
- `profile_y(points, xs)` (linear between control points, NaN outside), `simplify(points, tol_px)`.

### `pigmotion.surface`

World frame as in `fusion`: the probe rotates about its central depth axis = z, +z deeper; video i has
image-right along x_sign·aᵢ, aᵢ = (cos θᵢ, sin θᵢ) (`flip_y`: (cos θᵢ, −sin θᵢ); `ref_axis="y"`: components
exchanged). x and y are the lab axes named in the Orientation step. Handedness: the views assume that, seen
from the transducer looking along +z, +y is 90° counter-clockwise from +x, so (x, y, z) is **left-handed** and
(x, y, −z) is right-handed. Whether your labels give that depends on which way the probe turns
(`Session.handedness_text()`, written to the export as `handedness`); if they give the other handedness the
height map and 3D views are mirror images, the exported numbers are unaffected. The array (ray check only) lies on the sphere of radius `depth_mm` about
the origin on the z < 0 side, apex (0, 0, −depth_mm). With origin (ox, oy) px and m = mm/px, a skin-line
point (px, py) of video i is at

    r = x_sign·(px − ox)·m   along aᵢ,      z = (py − oy)·m        (z < 0: toward the transducer)

Image geometry as drawn: no sound-speed correction of depth or lateral scale.

- **Surface at time step k.** Every video with a line at k gives up to two spokes from the axis: r ≥ 0 at
  azimuth φᵢ = atan2(aᵢ.y, aᵢ.x) and r ≤ 0 at φᵢ + 180°, each z(ρ), ρ = |r|, piecewise linear over its
  measured [ρ_min, ρ_max]. Spokes at one azimuth are averaged where they overlap. At (ρ, φ) the two
  angularly adjacent spokes are evaluated at ρ, holding their edge height outside the measured range, and
  blended linearly in φ; *measured* = ρ inside the equally blended [ρ_min, ρ_max]. One spoke alone gives a
  surface of revolution.
- **Volume.** Voxel centres at integer multiples of `voxel_mm` (the origin is a voxel centre): x = y =
  (−n..n)·d, n = ⌈half_width / d⌉; z = (−m..b)·d, m = round(depth_mm / d), b = round(below_mm / d).
  `tensor[ix, iy, iz]` = `c_above_m_s` where z_mm[iz] < skin height(x_mm[ix], y_mm[iy]), else `c_below_m_s`;
  float32 (nx, ny, nz). Beyond the measured skin the surface continues at its edge height.
- **Ray check.** Aperture D on the sphere of radius R = depth_mm about the origin: rim half-angle
  α = asin(D / 2R); the rim ray at azimuth φ is ρ = −z·tan α. Every ray of the cone enters the skin at
  ρ ≤ the rim ray's crossing, so the surface is measured wherever the beam passes iff for every φ
  crossing(φ) ≤ measured ρ_max(φ) and ρ_min(φ) = 0. Margin = min over φ of ρ_max − crossing. This says
  nothing about the box: reach = max over φ of the crossing's |x| or |y| must also fit its lateral
  half-extent x_mm[-1] + voxel_mm / 2 (`cone_outside_box`); nor about how far apart in azimuth the skin
  lines are (`max_gap_deg`).

API (`ValueError` names what is missing: origin, scale, common length, skin lines)
- `build(session, ks=None, progress=None, cancel=None) -> SurfaceResult | None`: height maps and QA for the
  time steps `ks` (default: every k in [0, L) where a video has a line; a step uses whichever videos have
  one). None when cancelled. About 5 ms per time step (9 videos, 1 mm voxels, ±48 mm).
- `@dataclass SurfaceResult`: `frames (T,)` (synced k), `t_s`, `height_mm (T, nx, ny)` float32,
  `measured (T, nx, ny)` bool, `x_mm`, `y_mm`, `z_mm`, `c_above_m_s`, `c_below_m_s`, `voxel_mm`, `n_views (T,)`,
  `axis_mismatch_mm (T,)` (max − min over videos of the skin height at r = 0), `coverage_ok (T,)`,
  `coverage_margin_mm (T,)` (NaN without an aperture), `coverage_reach_mm (T,)` (largest |x| or |y| at
  which the cone meets the skin; NaN without an aperture), `coverage_hole_mm (T,)` (radius around the axis
  no skin line covers), `coverage_rim_in_tissue (T,)` bool (the skin is above the array rim),
  `max_gap_deg (T,)` (largest azimuth gap between neighbouring skin lines), `measured_radius_mm (T,)`,
  `angles_deg`, `names`, `mm_per_px`, `origin_px`, `fps`, `x_sign`, `flip_y`, `depth_mm`, `below_mm`,
  `half_width_mm` (the one used), `aperture_mm`; `length`, `shape` (nx, ny, nz), `box_half_mm`
  (x_mm[-1] + voxel_mm / 2), `cone_outside_box (T,)` bool (reach > box half-extent), `index_of(k)`,
  `volume(k_index)`, `summary()` (adds `cone_outside_box_frames`, `coverage_reach_mm_max`, `box_half_mm`,
  `coverage_hole_frames`, `coverage_rim_in_tissue_frames`, `max_gap_deg_max`).
- `volume(npz_path | result, k) -> float32 (nx, ny, nz)` m/s at synced slice index k (`KeyError` if not built).
- `save_surface(result, session, path) -> (npz, json)`: `name.npz` (everything `load_surface` / `volume`
  need; no pickle) and `name.json`: conventions in words (handedness, `azimuth_deg`, the array position),
  a `grid` block (`shape`, `origin_index` = [ix, iy, iz] of the origin voxel, first and last voxel centre
  of `x_mm`, `y_mm`, `z_mm`), settings, per-video inputs (`azimuth_deg` = atan2(y, x) of that video's
  +lateral axis; its image-right side is there when x_sign = +1, at +180° when x_sign = −1), QA summary, the
  full session. `load_surface(npz) -> SurfaceResult`.
- `write_tensors(result, out_dir, ks=None, stem="sound_speed") -> [paths]`: one `<stem>_<k:04d>.npy` per step.
- `coverage(session, k, dphi_deg=2) -> Coverage | None` (`ok`, `margin_mm`, `phi_worst_deg`, `hole_mm`,
  `rim_in_tissue`, `alpha_deg`, `reach_mm`, `phi_deg`, `crossing_rho_mm`, `measured_rho_mm`); `height_map(session, k,
  x_mm, y_mm) -> (z, measured)`; `profile_mm(session, i, k) -> (r_mm, z_mm)`; `axis_mismatch_mm(session, k)`;
  `measured_radius_mm(session, k=None)`; `grid(session) -> (x_mm, y_mm, z_mm)`; `volume_from_height`.
