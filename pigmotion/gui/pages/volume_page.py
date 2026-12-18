"""Surface stage 8: sound speeds and extent, the ray check, views of the surface, export.

surface.build runs on a worker thread from a snapshot of the session (debounced after a change, cancelled
when superseded); the page never builds or writes files on the GUI thread.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QProgressBar, QSlider, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ... import surface
from ...session import Session, Stage
from .. import theme, widgets
from ..controller import snapshot
from ..icons import ThemedIcons
from ..jobs import Runner
from ..surfaceviews import HeightMapView, Scene, SectionView, Surface3D
from ..widgets import NoWheelSpinBox, button, card, label, scroll_column
from .base import Page

REBUILD_TAGS = ("volume", "scale", "orient", "origin", "profiles", "start", "end", "length", "videos", "info",
                "angles")
DEBOUNCE_MS = 250
AXIS_WARN_MM = 1.0          # videos disagreeing by more than this about the skin height on the axis
GAP_WARN_DEG = 60.0         # skin lines farther apart in azimuth than this: the surface between is a guess
CONFIRM_BYTES = 1e9         # ask before writing more than this in tensors
MAX_MAP_BYTES = 2e9         # height maps + masks of all steps (T nx ny 5 bytes): above this nothing is built
HOLE_TOL_MM = 1e-6
SPEED_FIELDS = ("c_above_m_s", "c_below_m_s")     # scalars of the result: changing them needs no rebuild


def _size(nbytes: float) -> str:
    return f"{nbytes / 1e9:.2f} GB" if nbytes >= 1e9 else f"{nbytes / 1e6:.1f} MB"


def image_right_azimuth(session: Session, i: int) -> float:
    """Azimuth in [0, 360) of video i's image-right side in world x-y (surface.CONVENTIONS "azimuth_deg")."""
    ax, ay = session.lateral_axis(i)
    return (math.degrees(math.atan2(ay, ax)) + (180.0 if session.x_sign < 0 else 0.0)) % 360.0


def estimate_size(session: Session) -> dict | None:
    """What surface.build(session) would allocate, without building: T, nx, ny, nz, maps_bytes (float32
    height + bool mask per step), tensor_bytes (one float32 volume). None when the grid cannot be known yet
    (build then says why)."""
    try:
        x, y, z = surface.grid(session)
    except ValueError:
        return None
    L = session.common_length()
    T = len({k for v in session.videos for k in v.profiles if L is None or k < L})
    nx, ny, nz = len(x), len(y), len(z)
    return {"T": T, "nx": nx, "ny": ny, "nz": nz, "maps_bytes": float(T) * nx * ny * 5,
            "tensor_bytes": float(nx) * ny * nz * 4}


class _NoWheelDouble(QDoubleSpinBox):
    """Ignores the wheel unless focused (the settings column scrolls)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e) -> None:
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class VolumePage(Page):
    stage = Stage.VOLUME
    instruction_text = ("Enter the two sound speeds and the extent, check that the beam cone meets measured skin, "
                        "then export the height maps (and tensors) for the ray tracer.")
    gotoStage = Signal(object)

    # (field, label, lo, hi, step, decimals, suffix, special text for 0 = None, tip)
    FIELDS = (
        ("c_above_m_s", "Speed above the skin (water)", 300, 5000, 1, 1, " m/s", None,
         "Every voxel above the skin surface: the water standoff, also where the probe cannot see"),
        ("c_below_m_s", "Speed below the skin (tissue)", 300, 5000, 1, 1, " m/s", None,
         "Every voxel at or below the skin surface"),
        ("voxel_mm", "Voxel size", 0.1, 20, 0.1, 2, " mm", None,
         "Edge of the cubic voxels; the origin is a voxel centre"),
        ("half_width_mm", "Lateral half-width", 0, 1000, 1, 1, " mm", "auto",
         "The volume spans ± this in x and y. Auto = the measured skin radius (smallest over the breath). "
         "Wider than the measured skin, the surface continues at its edge height."),
        ("depth_mm", "Array radius (depth toward the transducer)", 1, 1000, 1, 1, " mm", None,
         "Extent above the origin = the array's radius of curvature (the array sits on the sphere of this "
         "radius about the origin). The aperture must stay below twice this."),
        ("below_mm", "Extent past the origin", 0, 1000, 1, 1, " mm", None,
         "How far the volume continues deeper than the origin"),
        ("aperture_mm", "Aperture diameter", 0, 1999, 1, 1, " mm", "none (no ray check)",
         "Diameter of the array's rim. The cone from the rim to the origin is drawn on the images and checked "
         "against the measured skin for every time step."),
    )

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.result: surface.SurfaceResult | None = None
        self.built: Session | None = None         # the snapshot `result` was built from
        self.error = ""                           # why there is no result
        self.t = 0                                # index into result.frames
        self._stale = True
        self._token: int | None = None
        self._cov: dict[int, object] = {}
        self._zrange = (-1.0, 0.0)
        self.estimate: dict | None = None         # size of what the last build was asked for (worker)
        self.too_big = False                      # ... and it was over MAX_MAP_BYTES: nothing built
        self.section_az = 0.0                     # exact azimuth of the cross-section
        self.plane_video: int | None = None       # the video whose image plane that is, if any
        self._speed_only = False
        self._export_discard = False              # a stopped export removes the tensors it wrote
        self._export_token: int | None = None
        self.last_export: tuple | None = None     # (npz, json, [tensor paths]) of the last finished export
        self._icons = ThemedIcons()
        self.runner = Runner(self, "surface-build")
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_built)
        self.exporter = Runner(self, "surface-export")
        self.exporter.progress.connect(self._on_export_progress)
        self.exporter.finished.connect(self._on_exported)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self._start_build)
        self._play = QTimer(self)
        self._play.timeout.connect(self._tick)
        ctrl.changed.connect(self._on_changed_any)
        theme.manager().changed.connect(self._on_theme)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)

        # -- left: settings, size, checklist, export ---------------------------------------------
        left = QVBoxLayout()
        left.setSpacing(8)
        c, lay = card("Sound-speed volume", margins=12, spacing=6)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(5)
        self.spin: dict[str, QDoubleSpinBox] = {}
        for r, (field, text, lo, hi, step, dec, suffix, special, tip) in enumerate(self.FIELDS):
            lb = label(text, "small", wrap=True)
            lb.setToolTip(tip)
            g.addWidget(lb, r, 0)
            sp = _NoWheelDouble()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(dec)
            sp.setSuffix(suffix)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.setFixedWidth(150)
            if special:
                sp.setSpecialValueText(special)
            sp.valueChanged.connect(lambda v, f=field: self._field_changed(f, v))
            g.addWidget(sp, r, 1)
            self.spin[field] = sp
        g.setColumnStretch(0, 1)
        lay.addLayout(g)
        self.size_lbl = label("", "small", wrap=True)
        lay.addWidget(self.size_lbl)
        left.addWidget(c)

        c, lay = card("Checklist", margins=12, spacing=6)
        self.check_lbl = label("", wrap=True)
        self.check_lbl.setTextFormat(Qt.RichText)
        self.check_lbl.linkActivated.connect(self._link)
        lay.addWidget(self.check_lbl)
        left.addWidget(c)

        c, lay = card("Export", margins=12, spacing=6)
        self.tensor_chk = QCheckBox("Also write tensors (.npy)")
        self.tensor_chk.setToolTip("One float32 (nx, ny, nz) sound-speed file per chosen time step, in a folder "
                                   "next to the .npz. pigmotion.surface.volume(npz, k) builds the same on demand.")
        self.tensor_chk.toggled.connect(self._update_export)
        lay.addWidget(self.tensor_chk)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.tensor_which = QComboBox()
        for key, text in (("all", "All steps"), ("current", "Current step"), ("every", "Every Nth step")):
            self.tensor_which.addItem(text, key)
        self.tensor_which.currentIndexChanged.connect(self._update_export)
        row.addWidget(self.tensor_which)
        self.every = NoWheelSpinBox()
        self.every.setRange(2, 1000)
        self.every.setValue(10)
        self.every.setPrefix("N = ")
        self.every.valueChanged.connect(self._update_export)
        row.addWidget(self.every)
        row.addStretch(1)
        lay.addLayout(row)
        self.tensor_lbl = label("", "small", wrap=True)
        lay.addWidget(self.tensor_lbl)
        brow = QHBoxLayout()
        self.export_btn = button("Export…", accent=True, big=True,
                                 tip="Writes name.npz (height maps for every time step, speeds, voxel size, "
                                     "origin) and name.json (conventions, settings, QA, the session)")
        self.export_btn.clicked.connect(self._export_dialog)
        brow.addWidget(self.export_btn)
        self.export_cancel = button("Cancel")
        self.export_cancel.clicked.connect(lambda: self.cancel_export())
        brow.addWidget(self.export_cancel)
        brow.addStretch(1)
        lay.addLayout(brow)
        self.export_bar = QProgressBar()
        self.export_bar.setTextVisible(False)
        lay.addWidget(self.export_bar)
        self.block_lbl = label("", "error", wrap=True)
        self.block_lbl.setTextFormat(Qt.RichText)
        self.block_lbl.linkActivated.connect(self._link)
        lay.addWidget(self.block_lbl)
        self.export_lbl = label("", "small", wrap=True)
        lay.addWidget(self.export_lbl)
        left.addWidget(c)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        left.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(lw, 392))

        # -- right: views + time ----------------------------------------------------------------
        pc, pl = card(None, margins=10, spacing=6)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.map = HeightMapView()
        self.tabs.addTab(self.map, "Height map")
        sec = QWidget()
        sv = QVBoxLayout(sec)
        sv.setContentsMargins(0, 6, 0, 0)
        sv.setSpacing(4)
        self.section = SectionView()
        sv.addWidget(self.section, 1)
        ar = QHBoxLayout()
        ar.setSpacing(8)
        ar.addWidget(label("Cut through azimuth", "small"))
        self.az = QSlider(Qt.Horizontal)
        self.az.setRange(0, 359)
        self.az.setFocusPolicy(Qt.NoFocus)
        self.az.setToolTip("Azimuth of the plot's right-hand side: the cut runs through the axis from this "
                           "azimuth + 180° (left) to this azimuth (right); measured from +x toward +y")
        self.az.valueChanged.connect(self._az_changed)
        ar.addWidget(self.az, 1)
        self.az_lbl = label("0°", "readout")
        self.az_lbl.setMinimumWidth(190)
        ar.addWidget(self.az_lbl)
        self.az_plane = QComboBox()
        self.az_plane.setToolTip("Cut along a video's image plane, image-right on the right as on the Segment page")
        self.az_plane.activated.connect(self.set_plane)
        ar.addWidget(self.az_plane)
        sv.addLayout(ar)
        self.tabs.addTab(sec, "Cross-section")
        self.view3d = Surface3D()
        self.tabs.addTab(self.view3d, "3D")
        self.tabs.currentChanged.connect(lambda _: self._show_step())
        pl.addWidget(self.tabs, 1)
        tr = QHBoxLayout()
        tr.setSpacing(6)
        self.play_btn = QToolButton()
        self.play_btn.setToolTip("Play / pause the time steps (Space)")
        self.play_btn.setFixedSize(30, 28)
        self.play_btn.setIconSize(QSize(18, 18))
        self.play_btn.setFocusPolicy(Qt.NoFocus)
        self._icons.bind(self.play_btn, "play")
        self.play_btn.clicked.connect(self.toggle_play)
        tr.addWidget(self.play_btn)
        self.time = QSlider(Qt.Horizontal)
        self.time.setRange(0, 0)
        self.time.setFocusPolicy(Qt.NoFocus)
        self.time.valueChanged.connect(self.set_step)
        tr.addWidget(self.time, 1)
        self.time_lbl = label("", "readout")
        self.time_lbl.setFont(theme.mono_font(12))
        self.time_lbl.setMinimumWidth(190)
        tr.addWidget(self.time_lbl)
        pl.addLayout(tr)
        br = QHBoxLayout()
        br.setSpacing(8)
        self.busy_bar = QProgressBar()
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedWidth(140)
        br.addWidget(self.busy_bar)
        self.busy_lbl = label("", "small")
        br.addWidget(self.busy_lbl, 1)
        self.step_lbl = label("", "small")
        self.step_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        br.addWidget(self.step_lbl, 2)
        pl.addLayout(br)
        root.addWidget(pc, 1)
        self.busy_bar.setVisible(False)
        self.export_bar.setVisible(False)
        self.export_cancel.setVisible(False)

    # -- state ----------------------------------------------------------------------------------
    @property
    def building(self) -> bool:
        """A build is pending (debounce) or running: `result` is not current."""
        return self._token is not None or self._debounce.isActive()

    @property
    def exporting(self) -> bool:
        return self._export_token is not None

    def _on_changed_any(self, tag: str) -> None:
        if tag in REBUILD_TAGS and not self._speed_only:
            self._stale = True
            if self.isVisible():
                self._schedule()

    def _on_theme(self) -> None:
        if self.isVisible():
            self._show_step()
            self._update_checklist()

    def on_reset(self) -> None:
        self.stop()
        self.runner.cancel()
        self._debounce.stop()
        self._token = None
        self.result, self.built, self.error, self.t, self._stale = None, None, "", 0, True
        self.estimate, self.too_big = None, False
        self.section_az, self.plane_video = 0.0, None
        self._cov.clear()
        self.last_export = None
        self.export_lbl.setText("")
        if self.exporting:                        # the export belonged to the session that just went away
            self.cancel_export(discard=True)
            self._export_token = None             # its completion is not reported in the new session
            QTimer.singleShot(0, lambda: self.ctrl.message.emit(
                "Export stopped: another session was opened. The tensor files it had written were removed."))

    def shutdown(self) -> None:
        self._play.stop()
        self._debounce.stop()
        self.runner.shutdown()
        if self.exporting:                        # MainWindow.closeEvent asked first
            self.cancel_export(discard=True)
        self.exporter.shutdown(timeout=60.0)

    def enter(self) -> None:
        self._show_settings()
        if self._stale or (self.result is None and self._token is None):
            self._start_build()
        self.refresh("enter")

    def leave(self) -> None:
        self.stop()

    def refresh(self, tag: str) -> None:
        if tag == "theme":
            return
        self._show_step()
        self._update_checklist()
        self._update_export()

    # -- settings -------------------------------------------------------------------------------
    def _show_settings(self) -> None:
        vol = self.s.volume
        for f, sp in self.spin.items():
            v = getattr(vol, f)
            sp.blockSignals(True)
            if f == "aperture_mm":
                sp.setMaximum(max(2 * vol.depth_mm - 0.1, 0.1))
            sp.setValue(0.0 if v is None else v)
            sp.blockSignals(False)
        self._show_auto_width()

    def _show_auto_width(self) -> None:
        r = self.result
        rad = float(r.measured_radius_mm.min()) if r is not None and r.length else float("nan")
        self.spin["half_width_mm"].setSpecialValueText(f"auto ({rad:.1f} mm)" if math.isfinite(rad) else "auto")
        self.spin["half_width_mm"].setToolTip(
            self.FIELDS[3][8] + (f"\nMeasured skin radius: {rad:.1f} mm." if math.isfinite(rad) else ""))

    def _field_changed(self, field: str, v: float) -> None:
        vol = self.s.volume
        new = None if (field in ("half_width_mm", "aperture_mm") and v <= 0) else float(v)
        if getattr(vol, field) == new:
            return
        setattr(vol, field, new)
        if field == "depth_mm":                   # aperture < 2 * depth (VolumeSettings.validate)
            ap = self.spin["aperture_mm"]
            ap.blockSignals(True)
            ap.setMaximum(max(2 * new - 0.1, 0.1))
            ap.blockSignals(False)
            if vol.aperture_mm is not None and vol.aperture_mm > ap.maximum():
                was, vol.aperture_mm = vol.aperture_mm, ap.maximum()
                self.ctrl.message.emit(f"Aperture reduced from {was:g} to {vol.aperture_mm:g} mm: it must stay "
                                       f"below twice the array radius ({new:g} mm)")
        r = self.result
        if (field in SPEED_FIELDS and r is not None and self.built is not None and not self.building
                and not self.exporting and not self._stale):
            setattr(r, field, new)                # the height maps do not depend on the speeds
            setattr(self.built.volume, field, new)
            self._speed_only = True
        try:
            self.ctrl.touch("volume")
        finally:
            self._speed_only = False

    def set_volume(self, **fields) -> None:
        """Programmatic entry (scripts/tests): through the spin boxes, None for the auto / no-check states."""
        for f, v in fields.items():
            self.spin[f].setValue(0.0 if v is None else float(v))

    # -- building -------------------------------------------------------------------------------
    def _schedule(self) -> None:
        self._debounce.start()
        self._show_busy()

    def _start_build(self) -> None:
        self._debounce.stop()
        self._stale = False
        snap = snapshot(self.s)

        def run(job):
            est = estimate_size(snap)
            if est is not None and est["maps_bytes"] > MAX_MAP_BYTES:
                return "too_big", None, snap, est
            res = surface.build(snap, progress=job.progress, cancel=job.cancelled)
            return None if res is None else ("ok", res, snap, est)
        self._token = self.runner.start(run)
        self._show_busy()

    def _on_progress(self, token: int, done: int, total: int) -> None:
        if token == self._token:
            self.busy_bar.setRange(0, total)
            self.busy_bar.setValue(done)

    def _on_built(self, token: int, out, err: str) -> None:
        if token != self._token:
            return
        self._token = None
        self.estimate, self.too_big = None, False
        if out is None:
            self.result, self.built = None, None
            self.error = err.split(": ", 1)[-1] if err else "cancelled"
        elif out[0] == "too_big":
            self.result, self.built, self.estimate, self.too_big = None, None, out[3], True
            self.error = self.size_problem()
        else:
            _, self.result, self.built, self.estimate = out
            self.error = ""
        self._cov.clear()
        r = self.result
        n = r.length if r is not None else 0
        if n:                                     # one colour scale for every step
            lo, hi = float(r.height_mm.min()), float(r.height_mm.max())
            self._zrange = (lo, hi) if hi - lo >= 1.0 else ((lo + hi) / 2 - 0.5, (lo + hi) / 2 + 0.5)
        self.t = min(self.t, max(n - 1, 0))
        self.time.blockSignals(True)
        self.time.setRange(0, max(n - 1, 0))
        self.time.setValue(self.t)
        self.time.blockSignals(False)
        self._fill_planes()
        self._show_auto_width()
        self._show_busy()
        if self.isVisible():
            self._show_step()
            self._update_checklist()
            self._update_export()

    def size_problem(self) -> str:
        """Why nothing was built, when the height maps would not fit ('' otherwise)."""
        e = self.estimate
        if not self.too_big or e is None:
            return ""
        return (f"{_size(e['maps_bytes'])} of height maps ({e['T']} time steps × {e['nx']} × {e['ny']}): increase "
                "the voxel size or reduce the half-width")

    def _show_busy(self) -> None:
        on = self.building
        self.busy_bar.setVisible(on)
        if on and self._token is None:
            self.busy_bar.setRange(0, 0)
        self.busy_lbl.setText("Building the surface…" if on else "")
        self._update_export()

    # -- time steps -----------------------------------------------------------------------------
    def set_step(self, t: int) -> None:
        r = self.result
        if r is None or not r.length:
            return
        self.t = min(max(int(t), 0), r.length - 1)
        if self.time.value() != self.t:
            self.time.blockSignals(True)
            self.time.setValue(self.t)
            self.time.blockSignals(False)
        self._show_step()
        self._update_export()

    def set_frame(self, k: int) -> None:
        """Go to the time step of synced slice index k."""
        if self.result is not None:
            try:
                self.set_step(self.result.index_of(k))
            except KeyError:
                pass

    def toggle_play(self) -> None:
        if self._play.isActive():
            self.stop()
        elif self.result is not None and self.result.length > 1:
            self._play.start(max(15, int(1000 / (self.result.fps or 30))))
            self._icons.set(self.play_btn, "pause")

    def stop(self) -> None:
        if self._play.isActive():
            self._play.stop()
            self._icons.set(self.play_btn, "play")

    def _tick(self) -> None:
        r = self.result
        if r is None or r.length < 2:
            self.stop()
            return
        self.set_step((self.t + 1) % r.length)

    def coverage(self, t: int):
        """surface.Coverage of step t (cached), None without an aperture."""
        r = self.result
        if r is None or self.built is None or r.aperture_mm is None:
            return None
        if t not in self._cov:
            try:
                self._cov[t] = surface.coverage(self.built, int(r.frames[t]))
            except ValueError:
                self._cov[t] = None
        return self._cov[t]

    def scene(self, t: int) -> Scene | None:
        r, b = self.result, self.built
        if r is None or b is None or not r.length:
            return None
        cov = self.coverage(t)
        spokes = [(image_right_azimuth(b, i), f"{v.angle_deg:g}°") for i, v in enumerate(b.videos)]
        return Scene(
            x_mm=r.x_mm, y_mm=r.y_mm, height=r.height_mm[t], measured=r.measured[t], z_range=self._zrange,
            depth_mm=r.depth_mm, below_mm=r.below_mm, c_above=r.c_above_m_s, c_below=r.c_below_m_s,
            frame=int(r.frames[t]), aperture_mm=r.aperture_mm,
            crossing_rho=None if cov is None else cov.crossing_rho_mm,
            measured_rho=None if cov is None else cov.measured_rho_mm,
            phi_deg=None if cov is None else cov.phi_deg, spokes=spokes)

    def _show_step(self) -> None:
        r = self.result
        sc = self.scene(self.t)
        msg = "" if sc is not None else (
            "Building the surface…" if self.building else f"Nothing to show yet: {self.error}." if self.error else "")
        cur = self.tabs.currentWidget()
        self.map.section_deg = self.section_az
        for view in (self.map, self.section, self.view3d):      # only the visible tab pays for a repaint
            if sc is None or view is cur or view.parentWidget() is cur:
                view.set_scene(sc, msg)
        if r is None or sc is None:
            self.time_lbl.setText("")
            self.step_lbl.setText("")
            return
        k = int(r.frames[self.t])
        self.time_lbl.setText(f"step {self.t + 1:>3}/{r.length} · {r.t_s[self.t]:5.2f} s")
        parts = [f"slice {k + 1}", f"{int(r.n_views[self.t])} of {len(r.names)} videos",
                 f"skin on the axis z = {float(sc.z_at([0.0], [0.0])[0]):.1f} mm"]
        cov = self.coverage(self.t)
        if cov is not None:
            parts.append(self.ray_text(cov))
        self.step_lbl.setText(" · ".join(parts))

    @staticmethod
    def ray_text(cov) -> str:
        """Ray check of one step; a failed one names its cause (the margin only when the margin is it)."""
        if cov.ok:
            return f"ray-check margin {cov.margin_mm:+.1f} mm"
        why = []
        if cov.margin_mm < 0:
            why.append(f"cone {-cov.margin_mm:.1f} mm outside the measured skin")
        if cov.hole_mm > HOLE_TOL_MM:
            why.append(f"axis not covered (no skin line within {cov.hole_mm:.1f} mm)")
        if cov.rim_in_tissue:
            why.append("skin above the array rim")
        return "ray check ✕ " + ", ".join(why)

    def _fill_planes(self) -> None:
        """The plane picker's videos; a cut along a video's plane follows that video's (new) azimuth."""
        self.az_plane.blockSignals(True)
        self.az_plane.clear()
        b = self.built
        for i, v in enumerate(b.videos if b is not None else []):
            self.az_plane.addItem(f"{v.angle_deg:g}° video", image_right_azimuth(b, i))
        self.az_plane.blockSignals(False)
        if self.plane_video is not None and self.plane_video < self.az_plane.count():
            self.set_plane(self.plane_video)
        else:
            self._az_changed(self.az.value())

    def set_plane(self, i: int) -> None:
        """Cut along video i's image plane: the plot's right side is that video's image-right (its exact
        azimuth, which need not be a whole degree)."""
        if not 0 <= i < self.az_plane.count():
            return
        self.section_az, self.plane_video = float(self.az_plane.itemData(i)) % 360.0, i
        self.az.blockSignals(True)
        self.az.setValue(int(round(self.section_az)) % 360)
        self.az.blockSignals(False)
        self._apply_section()

    def _az_changed(self, deg: int) -> None:
        self.section_az, self.plane_video = float(deg), None
        for j in range(self.az_plane.count()):        # the slider landed exactly on a video's image-right
            if abs((self.az_plane.itemData(j) - deg + 180.0) % 360.0 - 180.0) < 1e-6:
                self.plane_video = j
        self._apply_section()

    def _apply_section(self) -> None:
        j = self.plane_video
        name = None if j is None else self.az_plane.itemText(j)
        self.az_lbl.setText(f"{self.section_az:g}°" + (f" · the {name}'s image plane" if name else ""))
        if j is not None and self.az_plane.currentIndex() != j:
            self.az_plane.setCurrentIndex(j)
        self.section.set_azimuth(self.section_az, name)
        self.map.section_deg = self.section_az
        self.map.update()

    # -- checklist ------------------------------------------------------------------------------
    def _a(self, href: str, text: str) -> str:
        return f"<a href='{href}' style='color:{theme.tokens()['accent']}'>{text}</a>"

    def _link(self, href: str) -> None:
        if href.startswith("stage:"):
            self.gotoStage.emit(Stage(href[6:]))
        elif href.startswith("frame:"):
            self.set_frame(int(href[6:]))

    def blocking(self) -> list[tuple[str, Stage | None]]:
        """Session.problems() with the stage that fixes each (None: on this page)."""
        out = []
        for msg in self.s.problems():
            st = (Stage.IMPORT if msg == "no videos" else Stage.START if "no start frame" in msg else
                  Stage.END if "no end frame" in msg else Stage.SEGMENT if "skin line" in msg else
                  Stage.ORIGIN if msg.startswith("origin") else Stage.ORIENT if "image-right" in msg else
                  Stage.SCALE if msg.startswith("scale") else None)
            out.append((msg, st))
        if self.too_big:
            out.append((self.size_problem(), None))
        return out

    def warnings(self) -> list[tuple[str, str]]:
        """(text, link href) for what does not block the export but should be known (asked before exporting)."""
        r, s = self.result, self.s
        if r is None or not r.length:
            return []
        out = []
        sl = lambda t: f"slice {int(r.frames[t]) + 1}"
        bad = ~r.coverage_ok
        if bad.any():                              # name the cause; the margin only where the margin is it
            mar = np.where(np.isfinite(r.coverage_margin_mm), r.coverage_margin_mm, 0.0)
            hole = np.nan_to_num(r.coverage_hole_mm)
            why, first = [], None
            outside = bad & (mar < 0)
            if outside.any():
                w = int(np.argmin(np.where(outside, mar, np.inf)))
                why.append(f"the beam cone meets the skin outside the measured footprint ({int(outside.sum())} "
                           f"steps, worst {mar[w]:.1f} mm at {sl(w)})")
                first = w
            if (hole > HOLE_TOL_MM).any():
                w = int(np.argmax(hole))
                why.append(f"axis not covered: no skin line within {hole[w]:.1f} mm of it "
                           f"({int((hole > HOLE_TOL_MM).sum())} steps, {sl(w)})")
                first = w if first is None else first
            if r.coverage_rim_in_tissue.any():
                w = int(np.flatnonzero(r.coverage_rim_in_tissue)[0])
                why.append(f"skin above the array rim ({int(r.coverage_rim_in_tissue.sum())} steps, first {sl(w)})")
                first = w if first is None else first
            first = int(np.flatnonzero(bad)[0]) if first is None else first
            out.append((f"Ray check fails on {int(bad.sum())} of {r.length} time steps: " + ("; ".join(why) or sl(first)),
                        f"frame:{int(r.frames[first])}"))
        box = r.cone_outside_box
        if box.any():
            w = int(np.nanargmax(np.where(box, r.coverage_reach_mm, -np.inf)))
            need = math.ceil(float(r.coverage_reach_mm[w]))
            out.append((f"The beam cone meets the skin up to {need} mm off-axis but the box only reaches "
                        f"±{r.box_half_mm:g} mm ({sl(w)}): enter a lateral half-width of at least {need} mm",
                        f"frame:{int(r.frames[w])}"))
        mis = r.axis_mismatch_mm
        if np.isfinite(mis).any() and np.nanmax(mis) > AXIS_WARN_MM:
            w = int(np.nanargmax(mis))
            out.append((f"Videos disagree about the skin height on the axis by up to {mis[w]:.1f} mm (slice "
                        f"{int(r.frames[w]) + 1}): check the origin column and the lines there",
                        f"frame:{int(r.frames[w])}"))
        nv = len(r.names)
        few = np.flatnonzero(r.n_views < nv)
        if few.size:
            out.append((f"{few.size} time step{'s' if few.size != 1 else ''} use fewer than {nv} videos "
                        f"(fewest: {int(r.n_views.min())})", f"stage:{Stage.SEGMENT.value}"))
        gap, w = self.max_gap()
        if gap > GAP_WARN_DEG + 1e-6 or nv < 2:
            out.append((f"Skin lines every ≤ {gap:.0f}° in azimuth" + (" (one video)" if nv < 2 else "")
                        + f": the surface between them is interpolated across {gap:.0f}° ({sl(w)})",
                        f"frame:{int(r.frames[w])}"))
        return out

    def max_gap(self) -> tuple[float, int]:
        """(largest azimuth gap between neighbouring skin lines over all steps in deg, its step index)."""
        r = self.result
        w = int(np.argmax(r.max_gap_deg))
        return float(r.max_gap_deg[w]), w

    def checklist(self) -> list[tuple[bool | None, str, str, str]]:
        """(ok | None = note, text, kind 'bad' | 'warn', link href) rows (also used by tests)."""
        s, r = self.s, self.result
        L = s.common_length()
        nv = len(s.videos)
        st = lambda stage: f"stage:{stage.value}"
        rows = [(L is not None, f"Synced slice: L = {L} frames" if L else "Start/end frames incomplete", "bad",
                 st(Stage.START))]
        if L is not None:
            done, total = s.segment_progress()
            seg = len(s.segmented_videos())
            pins = sum(len(v.pinned) for v in s.videos)
            rows.append((seg == nv, f"Skin line on every frame of {nv} videos ({pins} hand-edited)" if seg == nv else
                         f"{total - done} frames without a skin line ({seg} of {nv} videos done)", "bad",
                         st(Stage.SEGMENT)))
        o = s.origin
        rows.append((o is not None, f"Origin at column {o[0]:.1f}, row {o[1]:.1f} px" if o else "Origin not set",
                     "bad", st(Stage.ORIGIN)))
        ot = s.orientation_text()
        rows.append((s.orientation_complete(), ot[0].upper() + ot[1:] if ot else "Image-right direction not labelled",
                     "bad", st(Stage.ORIENT)))
        m = s.scale.mm_per_px
        rows.append((m is not None, f"Scale {m:.4f} mm/px" if m else "No scale: the volume is in mm", "bad",
                     st(Stage.SCALE)))
        try:
            s.volume.validate()
        except ValueError as e:
            rows.append((False, f"Volume settings: {e}", "bad", ""))
        if self.too_big:
            rows.append((False, self.size_problem(), "bad", ""))
        if r is None or not r.length:
            return rows
        warns = self.warnings()
        if r.aperture_mm is None:
            rows.append((None, "Ray check off: enter the aperture diameter to check that the beam cone meets "
                               "measured skin", "warn", ""))
        elif r.coverage_ok.all():
            mar = r.coverage_margin_mm
            w = int(np.nanargmin(mar))
            rows.append((True, f"Beam cone inside the measured skin on all {r.length} time steps (smallest margin "
                               f"{mar[w]:.1f} mm at slice {int(r.frames[w]) + 1})", "warn", f"frame:{int(r.frames[w])}"))
        mis = r.axis_mismatch_mm
        if np.isfinite(mis).any() and np.nanmax(mis) <= AXIS_WARN_MM:
            rows.append((True, f"Videos agree about the skin height on the axis within {np.nanmax(mis):.2f} mm",
                         "warn", ""))
        gap, _ = self.max_gap()
        if gap <= GAP_WARN_DEG + 1e-6 and nv > 1:
            rows.append((True, f"Skin lines every ≤ {gap:.0f}° in azimuth", "warn", ""))
        rows += [(False, text, "warn", href) for text, href in warns]
        rad = float(r.measured_radius_mm.min())
        if r.half_width_mm > rad + 1e-9:
            rows.append((None, f"Half-width {r.half_width_mm:.1f} mm is wider than the measured skin ({rad:.1f} mm): "
                               "beyond it the surface is held at its edge height", "warn", ""))
        return rows

    def _update_checklist(self) -> None:
        t = theme.tokens()
        col = {"bad": t["danger"], "warn": t["warning"]}
        lines = []
        for ok, text, kind, href in self.checklist():
            sym = "✓" if ok else ("–" if ok is None else ("✕" if kind == "bad" else "!"))
            c = t["success"] if ok else (t["muted"] if ok is None else col[kind])
            body = self._a(href, text) if (href and not ok) else text
            lines.append(f"<span style='color:{c}'>{sym}</span>&nbsp; {body}")
        self.check_lbl.setText("<br>".join(lines))
        self.size_lbl.setText(self.size_text())

    def size_text(self) -> str:
        """The Tensor line: shape, the grid's real extents, bytes per tensor and of the height maps."""
        r, e = self.result, self.estimate
        if r is not None and r.length:
            nx, ny, nz = r.shape
            maps = r.length * nx * ny * 5
            return (f"Tensor {nx} × {ny} × {nz} voxels (x, y, z): x, y ±{r.x_mm[-1]:g} mm, z {r.z_mm[0]:g} to "
                    f"{r.z_mm[-1]:g} mm (voxel centres) · {_size(nx * ny * nz * 4)} per step · {r.length} time "
                    f"steps ({_size(maps)} of height maps)")
        if self.too_big and e is not None:
            return (f"Tensor {e['nx']} × {e['ny']} × {e['nz']} voxels · {_size(e['tensor_bytes'])} per step · "
                    f"{e['T']} time steps: {_size(e['maps_bytes'])} of height maps, not built "
                    f"(limit {_size(MAX_MAP_BYTES)})")
        return "Tensor size: " + ("building…" if self.building else "—")

    # -- export ---------------------------------------------------------------------------------
    def tensor_frames(self, which: str | None = None, every: int | None = None) -> list[int]:
        """Synced slice indices the tensor option would write."""
        r = self.result
        if r is None or not r.length:
            return []
        which = which or self.tensor_which.currentData()
        if which == "current":
            return [int(r.frames[self.t])]
        if which == "every":
            return [int(k) for k in r.frames[::max(1, every or self.every.value())]]
        return [int(k) for k in r.frames]

    def tensor_bytes(self, n: int) -> float:
        r = self.result
        return 0.0 if r is None else float(np.prod(r.shape)) * 4 * n

    def _update_export(self) -> None:
        r = self.result
        on = self.tensor_chk.isChecked()
        self.tensor_which.setEnabled(on)
        self.every.setVisible(on and self.tensor_which.currentData() == "every")
        ks = self.tensor_frames() if on else []
        if not on:
            self.tensor_lbl.setText("Height maps only: a small .npz; surface.volume(npz, k) returns any step's "
                                    "tensor.")
        elif r is None:
            self.tensor_lbl.setText("")
        else:
            self.tensor_lbl.setText(f"{len(ks)} file{'s' if len(ks) != 1 else ''} × {_size(self.tensor_bytes(1))} = "
                                    f"{_size(self.tensor_bytes(len(ks)))}, in <name>_tensors/ next to the .npz")
        block = self.blocking()
        ready = not block and r is not None and r.length > 0 and not self.building and not self.exporting
        self.export_btn.setEnabled(ready)
        self.export_btn.setText("Exporting…" if self.exporting else "Export…")
        self.export_cancel.setVisible(self.exporting)
        self.export_bar.setVisible(self.exporting)
        why = []
        for msg, st in block[:6]:
            why.append(msg + (f" — {self._a('stage:' + st.value, 'fix')}" if st is not None else ""))
        if len(block) > 6:
            why.append(f"… and {len(block) - 6} more")
        self.block_lbl.setText("Export blocked: " + "; ".join(why) if block else
                               ("" if r is not None or self.building or not self.error else
                                f"No surface: {self.error}"))
        self.block_lbl.setVisible(bool(self.block_lbl.text()))

    def _default_name(self) -> str:
        p = self.ctrl.path
        stem = p.name.replace(".session.json", "").replace(".json", "") if p else "surface"
        return stem + "_surface.npz"

    def export_caveats(self) -> list[str]:
        return [text + "." for text, _ in self.warnings()]

    def confirm_export(self) -> bool:
        cav = self.export_caveats()
        return not cav or widgets.confirm(self, "Export with warnings?", "\n\n".join(cav), "Export anyway", "Go back")

    def _export_dialog(self) -> None:
        if not self.confirm_export():
            return
        start = str(Path.home() / self._default_name())
        f, _ = QFileDialog.getSaveFileName(self, "Export surface", start, "Surface (*.npz)",
                                           options=QFileDialog.DontConfirmOverwrite)     # export_to asks, for both files
        if f:
            self.export_to(f, tensors=self.tensor_which.currentData() if self.tensor_chk.isChecked() else None,
                           every=self.every.value())

    def export_to(self, path: str | Path, tensors: str | None = None, every: int | None = None) -> bool:
        """Write <name>.npz + <name>.json, and with tensors in ('all', 'current', 'every') the .npy tensors into
        <name>_tensors/, on a worker thread (wait for `exporting` to clear; `last_export` has the paths).
        False if blocked, still building, or declined."""
        r = self.result
        if r is None or not r.length or self.blocking() or self.building or self.exporting:
            return False
        npz = Path(path).with_suffix(".npz")
        js = npz.with_suffix(".json")
        out_dir = npz.with_name(npz.stem + "_tensors")
        have = [q.name for q in (npz, js) if q.exists()]
        if have and not widgets.confirm(
                self, "Replace the existing export?",
                f"{' and '.join(have)} already exist{'s' if len(have) == 1 else ''} in {npz.parent}.\n\n"
                f"Exporting writes both {npz.name} and {js.name} and replaces them.", "Overwrite", "Cancel"):
            return False
        ks = self.tensor_frames(tensors, every) if tensors else []
        old = sorted(out_dir.glob("sound_speed_*.npy")) if (ks and out_dir.is_dir()) else []
        if old and not widgets.confirm(
                self, "Replace the tensor files?",
                f"{out_dir.name}/ holds {len(old)} tensor file{'s' if len(old) != 1 else ''} from an earlier export. "
                f"Replace {'them' if len(old) != 1 else 'it'} with the {len(ks)} of this export?\n\n"
                "Otherwise only the .npz and .json are written and the folder is left as it is.",
                f"Replace {len(old)} file{'s' if len(old) != 1 else ''}", "Skip the tensors"):
            ks, old = [], []
        total = self.tensor_bytes(len(ks))
        if total > CONFIRM_BYTES and not widgets.confirm(
                self, "Write the tensors?",
                f"{len(ks)} tensors of {_size(self.tensor_bytes(1))} each take {_size(total)} on disk.",
                f"Write {_size(total)}", "Cancel"):
            return False
        snap = self.built
        steps = 1 + len(ks)
        self._export_discard = False

        def run(job):
            job.progress(0, steps)
            a, b = surface.save_surface(r, snap, npz)
            job.progress(1, steps)
            files = []
            if ks and not job.cancelled():
                for q in old:                         # exactly the earlier export's tensors, nothing else
                    q.unlink(missing_ok=True)
            for n, k in enumerate(ks):
                if job.cancelled():
                    break
                files += surface.write_tensors(r, out_dir, [k])
                job.progress(2 + n, steps)
            discarded = False
            if job.cancelled() and self._export_discard:     # stopped by closing / another session: no partial set
                for q in files:
                    q.unlink(missing_ok=True)
                try:
                    out_dir.rmdir()
                except OSError:
                    pass
                files, discarded = [], True
            return a, b, files, len(ks), discarded
        self.last_export = None
        self.export_lbl.setText("")
        self.export_bar.setRange(0, steps)
        self.export_bar.setValue(0)
        self._export_token = self.exporter.start(run)
        self._update_export()
        return True

    def cancel_export(self, discard: bool = False) -> None:
        """Stops before the next tensor. discard=False (the Cancel button): what is written stays and the
        note says how many; discard=True (window closing, session replaced): this run's tensors are removed."""
        self._export_discard = discard
        self.exporter.cancel()

    def _on_export_progress(self, token: int, done: int, total: int) -> None:
        if token == self._export_token:
            self.export_bar.setRange(0, total)
            self.export_bar.setValue(done)

    def _on_exported(self, token: int, out, err: str) -> None:
        if token != self._export_token:
            return
        self._export_token = None
        if out is None:
            self.export_lbl.setText(f"Export failed: {err}")
            self.ctrl.message.emit(f"Export failed: {err}")
        else:
            npz, js, files, asked, discarded = out
            self.last_export = (npz, js, files)
            txt = f"Saved {npz} and {js.name}"
            if asked:
                txt += (f", and {len(files)} tensor{'s' if len(files) != 1 else ''} in {files[0].parent.name}/"
                        if files else "")
                if len(files) < asked:
                    txt += (f" (cancelled after {len(files)} of {asked} tensors: the folder is incomplete)"
                            if not discarded else " (export stopped: its tensor files were removed)")
            self.export_lbl.setText(txt)
            self.ctrl.message.emit(f"Exported {npz.name}")
        self._update_export()

    def shortcut(self, name: str) -> bool:
        r = self.result
        if r is None or not r.length:
            return False
        step = {"left": -1, "right": 1, "shift_left": -10, "shift_right": 10, "home": -10**9, "end": 10**9}.get(name)
        if name == "space":
            self.toggle_play()
            return True
        if step is None:
            return False
        self.stop()
        self.set_step(self.t + step)
        return True
