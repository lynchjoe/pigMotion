"""Stage 7: fused trajectory table, plots, residuals, CSV export and clipboard copy."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox,
                               QSlider, QTableView, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ...export import csv_columns, export
from ...fusion import CLOSURE_WARN_MM, CLOSURE_WARN_PX, FusionResult, fuse_session
from ...session import DEFAULT_FEATURE_WIDTH_MM, Stage
from .. import theme, widgets
from ..plots import PathPlot, TracePlot
from ..view3d import Trajectory3DPanel
from ..widgets import button, card, label
from .base import Page

LOG_LAMBDA = (-6.0, 0.0, 0.05)    # smoothing slider: log10(s^4) range and step


def lambda_text(v: float) -> str:
    m, e = f"{v:.1e}".split("e")
    return f"{float(m):g}e{int(e)} s⁴"


HEADER = {"frame": "frame", "t_s": "t (s)", "x_px": "x (px)", "y_px": "y (px)", "z_px": "z (px)",
          "x_mm": "x (mm)", "y_mm": "y (mm)", "z_mm": "z (mm)", "n_views": "views"}


class ResultModel(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.r: FusionResult | None = None
        self.cols: list[str] = []
        self.provisional = False     # orientation not labelled: x/y are provisional (C7)

    def set_result(self, r: FusionResult | None, provisional: bool = False) -> None:
        self.beginResetModel()
        self.r = r
        self.provisional = provisional
        self.cols = csv_columns(r) if r is not None else []
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if self.r is None or parent.isValid() else self.r.length

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.cols)

    def headerData(self, s, o, role=Qt.DisplayRole):
        if o != Qt.Horizontal:
            return None
        c = self.cols[s]
        if role == Qt.DisplayRole:
            return HEADER[c] + ("*" if self.provisional and c[0] in "xy" else "")
        if role == Qt.ToolTipRole and self.provisional and c[0] in "xy":
            return "Provisional until the image-right directions are labelled on the Orientation step"
        if role == Qt.ToolTipRole and c == "n_views":
            return "Fused videos with the feature visible (clicked or interpolated); 0 = bridged by smoothing"
        return None

    def value(self, row: int, col: int) -> float:
        r, c = self.r, self.cols[col]
        if c == "frame":
            return float(r.frames[row])
        if c == "t_s":
            return float(r.t_s[row])
        if c == "n_views":
            return float(r.n_views[row])
        xyz = r.xyz_px if c.endswith("_px") else r.xyz_mm
        return float(xyz[row, "xyz".index(c[0])])

    def data(self, ix, role=Qt.DisplayRole):
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role != Qt.DisplayRole:
            return None
        v = self.value(ix.row(), ix.column())
        if not np.isfinite(v):
            return "—"
        c = ix.column()
        name = self.cols[c]
        if name in ("frame", "n_views"):
            return f"{int(v)}"
        nd = 3 if name.endswith("_mm") or name == "t_s" else 2
        txt = f"{v:.{nd}f}"
        return txt[1:] if txt.startswith("-") and float(txt) == 0 else txt   # no "-0.00"


def _cap(text: str | None) -> str | None:
    return text[0].upper() + text[1:] if text else text


def _ranges(ks: list[int], most: int = 4) -> str:
    """[3, 4, 5, 9] -> "3–5, 9" (first `most` runs, then "…")."""
    runs: list[list[int]] = []
    for k in ks:
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    txt = [f"{a}" if a == b else f"{a}–{b}" for a, b in runs[:most]]
    return ", ".join(txt) + (", …" if len(runs) > most else "")


class _ResultTable(QTableView):
    """Columns are sized per result (ResultsPage.refresh); only the stretched last one must follow resizes,
    or it keeps the width it was stretched to in a wider window."""

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        n = self.model().columnCount() if self.model() is not None else 0
        if n:
            self.resizeColumnToContents(n - 1)


class ResultsPage(Page):
    stage = Stage.EXPORT
    instruction_text = "Review the fused 3D trajectory, then export it as CSV (with a JSON of all picks and settings)."
    gotoStage = Signal(object)

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.result: FusionResult | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(8)
        self.banner = label("", "warn", wrap=True)
        self.banner.setTextFormat(Qt.RichText)
        self.banner.linkActivated.connect(self._link)
        left.addWidget(self.banner)
        hdr = QHBoxLayout()
        hdr.addWidget(label("Fused coordinates", "h2"))
        hdr.addStretch(1)
        self.summary_lbl = label("", "muted")
        hdr.addWidget(self.summary_lbl)
        left.addLayout(hdr)
        self.used_lbl = label("", "small", wrap=True)
        left.addWidget(self.used_lbl)
        self.model = ResultModel()
        self.table = _ResultTable()
        self.table.setModel(self.model)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        # sized once per new result (refresh): ResizeToContents re-measured every cell on each restyle (~0.5 s
        # per theme toggle with L ~ 230)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.selectionModel().currentRowChanged.connect(lambda cur, _: self.set_frame(cur.row()))
        left.addWidget(self.table, 1)
        fc, fl = card(None, margins=10, spacing=4)
        fh = QHBoxLayout()
        fh.addWidget(label("Smoothing", "h2"))
        fh.addStretch(1)
        self.lam_lbl = label("", "readout")
        fh.addWidget(self.lam_lbl)
        fl.addLayout(fh)
        self.lam = QSlider(Qt.Horizontal)
        lo, hi, st = LOG_LAMBDA
        self.lam.setRange(round(lo / st), round(hi / st))
        self.lam.setToolTip("λ (log scale): weight of the trajectory's curvature against the clicks. Larger = "
                            "smoother; the default smoothing alone costs under 2 % of a breath's amplitude.")
        self.lam.valueChanged.connect(self._lam_moved)
        fl.addWidget(self.lam)
        sr = QHBoxLayout()
        sr.addWidget(label("Slice thickness", "small"))
        self.slice = QDoubleSpinBox()
        self.slice.setRange(0.0, 30.0)
        self.slice.setSingleStep(0.5)
        self.slice.setDecimals(1)
        self.slice.setSuffix(" mm")
        self.slice.setToolTip("Elevational slice thickness: with the feature width it sets how far out of a "
                              "video's plane the feature may be while that video still sees it")
        self.slice.valueChanged.connect(self._slice_changed)
        sr.addWidget(self.slice)
        sr.addStretch(1)
        self.sigma_lbl = label("", "small")
        sr.addWidget(self.sigma_lbl)
        fl.addLayout(sr)
        left.addWidget(fc)
        self._refuse = QTimer(self)
        self._refuse.setSingleShot(True)
        self._refuse.setInterval(60)
        self._refuse.timeout.connect(lambda: self.ctrl.commit("fusion"))
        brow = QHBoxLayout()
        self.export_btn = button("Export CSV…", accent=True, big=True)
        self.export_btn.clicked.connect(self._export_dialog)
        self.copy_btn = button("Copy to clipboard", big=True)
        self.copy_btn.setToolTip("Tab-separated, ready to paste into a spreadsheet")
        self.copy_btn.clicked.connect(self.copy)
        brow.addWidget(self.export_btn)
        brow.addWidget(self.copy_btn)
        brow.addStretch(1)
        left.addLayout(brow)
        self.block_lbl = label("", "error", wrap=True)
        self.block_lbl.setTextFormat(Qt.RichText)
        self.block_lbl.linkActivated.connect(self._link)
        left.addWidget(self.block_lbl)
        self.export_lbl = label("", "small", wrap=True)
        left.addWidget(self.export_lbl)
        lw = QWidget()
        lw.setLayout(left)
        left.setContentsMargins(0, 0, 0, 0)
        lw.setMinimumWidth(380)
        root.addWidget(lw, 5)

        right = QVBoxLayout()
        right.setSpacing(10)
        pc, pl = card(None, margins=10, spacing=6)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        plots = QWidget()
        pv = QVBoxLayout(plots)
        pv.setContentsMargins(0, 6, 0, 0)
        self.trace = TracePlot()
        self.trace.setMinimumHeight(120)
        pv.addWidget(self.trace, 3)
        prow = QHBoxLayout()
        self.xy = PathPlot("x", "y")
        self.xz = PathPlot("x", "z", b_down=True)
        self.yz = PathPlot("y", "z", b_down=True)
        for w in (self.xy, self.xz, self.yz):
            w.setMinimumHeight(96)
            prow.addWidget(w)
        pv.addLayout(prow, 3)
        self.tabs.addTab(plots, "Plots")
        self.view3d = Trajectory3DPanel()
        self.view3d.view.frameChanged.connect(self._frame_from_3d)
        self.tabs.addTab(self.view3d, "3D")
        pl.addWidget(self.tabs, 1)
        right.addWidget(pc, 3)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        rc, rl = card("Fit residuals (pick noise, px)")
        self.res_lbl = label("", "small", wrap=True)
        self.res_lbl.setTextFormat(Qt.RichText)
        rl.addWidget(self.res_lbl)
        self.res_table = QTableWidget(0, 3)
        self.res_table.setHorizontalHeaderLabels(["Video", "Lateral", "Depth"])
        self.res_table.setToolTip("RMS of the fit's data-term residuals over the frames where each video sees the "
                                  "feature:\nlateral a·p − u, depth z − w.")
        self.res_table.verticalHeader().setVisible(False)
        self.res_table.verticalHeader().setDefaultSectionSize(20)
        self.res_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.res_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.res_table.setFocusPolicy(Qt.NoFocus)
        self.res_table.setShowGrid(False)
        self.res_table.setFont(theme.ui_font(12))
        self.res_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        rl.addWidget(self.res_table, 1)
        bottom.addWidget(rc, 1)
        cc, cl = card("Checklist")
        self.check_lbl = label("", wrap=True)
        self.check_lbl.setTextFormat(Qt.RichText)
        self.check_lbl.linkActivated.connect(self._link)
        cl.addWidget(self.check_lbl)
        cl.addStretch(1)
        bottom.addWidget(cc, 1)
        right.addLayout(bottom, 2)
        rw = QWidget()
        rw.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        root.addWidget(rw, 6)
        theme.manager().changed.connect(self._on_theme)   # bound method: auto-disconnects on delete

    def _link(self, href: str) -> None:
        if href.startswith("stage:"):
            self.gotoStage.emit(Stage(href[6:]))

    def enter(self) -> None:
        self.export_lbl.setText("")
        self._show_settings()
        self.refresh("enter")

    def _show_settings(self) -> None:
        s = self.s
        lo, hi, st = LOG_LAMBDA
        for w, v in ((self.lam, round(min(max(math.log10(max(s.smoothing, 1e-12)), lo), hi) / st)),
                     (self.slice, s.slice_mm)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.lam_lbl.setText(lambda_text(s.smoothing))

    def _lam_moved(self, v: int) -> None:
        self.s.smoothing = 10 ** (v * LOG_LAMBDA[2])
        self.lam_lbl.setText(lambda_text(self.s.smoothing))
        self._refuse.start()                    # debounced re-fuse while dragging

    def _slice_changed(self, v: float) -> None:
        self.s.slice_mm = float(v)
        self._refuse.start()

    def set_frame(self, k: int) -> None:
        """Current frame for the trace cursor, path markers and 3D marker (table row selection)."""
        r = self.result
        if r is None or not 0 <= k < r.length:
            return
        self.trace.cursor = k
        self.trace.update()
        for w in (self.xy, self.xz, self.yz):
            w.current = k
            w.update()
        if self.view3d.view.frame != k:
            self.view3d.view.set_frame(k)

    def _frame_from_3d(self, k: int) -> None:
        self.set_frame(k)
        if not self.view3d.playing and self.table.currentIndex().row() != k:
            self.table.selectRow(k)

    def blocking(self) -> list[tuple[str, Stage]]:
        s = self.s
        out = []
        if s.common_length() is None:
            out.append(("start/end frames incomplete", Stage.START))
        elif not s.complete_videos():
            out.append(("no video has every required frame labelled", Stage.CLICK))
        out += [(m, Stage.ORIENT) for m in s._orientation_problems()]
        return out

    def _a(self, stage: Stage, text: str) -> str:
        return f"<a href='stage:{stage.value}' style='color:{theme.tokens()['accent']}'>{text}</a>"

    def refresh(self, tag: str) -> None:
        s = self.s
        t = theme.tokens()
        prov = not s.orientation_complete()
        if tag != "theme":                  # a colour change leaves the numbers alone
            try:
                self.result = fuse_session(s) if s.common_length() else None
            except ValueError:
                self.result = None
            self.model.set_result(self.result, provisional=prov)
            self.table.resizeColumnsToContents()
        r = self.result
        self.banner.setText(f"<b>x/y sign provisional</b> — {self._a(Stage.ORIENT, 'label the image-right directions on Orientation')} "
                            "before trusting x and y (marked *)." if prov else "")
        self.banner.setVisible(prov)
        mm = r is not None and r.xyz_mm is not None
        star = "*" if prov else ""
        self.res_table.setRowCount(0)
        if r is not None:
            xyz = r.xyz_mm if mm else r.xyz_px
            unit = "mm" if mm else "px"
            x, y, z = xyz.T
            gaps = r.bridged_frames()
            msg = "" if np.isfinite(xyz).any() else "No complete videos yet"
            if gaps and not msg:
                msg = f"{len(gaps)} frame{'s' if len(gaps) != 1 else ''} not seen in any video: bridged (dashed)"
            cur = self.trace.cursor if self.trace.cursor is not None and self.trace.cursor < r.length else None
            self.trace.set_data(r.frames, [(f"x{star}", x, "x"), (f"y{star}", y, "y"), ("z (+deeper)", z, "z")], unit,
                                cursor=cur, message=msg, dashed=r.bridged)
            for w, a, b in ((self.xy, x, y), (self.xz, x, z), (self.yz, y, z)):
                ok = np.isfinite(a).any() and np.isfinite(b).any()
                w.set_data(a, b, unit, cur, message="" if ok else "undetermined", dashed=r.bridged)
            if tag != "theme":
                self.view3d.set_data(xyz, r.bridged, np.isfinite(r.u_px), [v.angle_deg for v in s.videos],
                                     s.flip_y, unit, r.fps, s.ref_axis)
            self.sigma_lbl.setText(f"pick noise σ {r.sigma_px:.2f} px" + ("" if r.sigma_measured else " (default)"))
            self.sigma_lbl.setToolTip("Used for the out-of-plane weights μᵢ = (σ / hᵢ)²: measured from the fit's "
                                      "lateral residuals when there are enough, else the default")
            used = [i for i in range(len(s.videos)) if r.used[i]]
            self.summary_lbl.setText(f"L = {r.length} frames · {r.length / r.fps:.2f} s · "
                                     f"{'mm and px' if mm else 'px only'}")
            excl = [i for i in range(len(s.videos)) if not r.used[i]]
            self.used_lbl.setText(f"Fused from {len(used)} of {len(s.videos)} videos: "
                                  + (", ".join(self.ctrl.angle_label(i) for i in used) or "none")
                                  + (f" · left out (incomplete): {', '.join(self.ctrl.angle_label(i) for i in excl)}"
                                     if excl else ""))

            def f(v, need_ok=True, units=True):
                if not need_ok or not np.isfinite(v):
                    return "—"
                return f"{v:.2f}" + (" px" + (f" ({v * r.mm_per_px:.3f} mm)" if mm else "") if units else "")
            nu = len(used)
            self.res_lbl.setText(f"Overall lateral {f(r.overall_lateral_rms_px)}  ·  depth {f(r.overall_depth_rms_px)}"
                                 f"<br>Loop closure gap {self.closure_text(r)}")
            self.res_lbl.setToolTip("Closure gap: where the fit would end if it were not forced to close (same "
                                    "settings). The closed fit absorbs it near the end and start of the breath, "
                                    "so the residuals there include it.")
            self.res_table.setRowCount(nu)
            for row, i in enumerate(used):
                for c, txt in enumerate((self.ctrl.angle_label(i), f(r.lateral_rms_px[i], units=False),
                                         f(r.depth_rms_px[i], units=False))):
                    it = QTableWidgetItem(txt)
                    it.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                    self.res_table.setItem(row, c, it)
        else:
            self.summary_lbl.setText("")
            self.used_lbl.setText("")
            self.res_lbl.setText("")
            self.sigma_lbl.setText("")
            self.view3d.set_data(np.zeros((0, 3)))
            for w in (self.trace, self.xy, self.xz, self.yz):
                w.message = "No result yet"
                w.update()
        # checklist (items link to their stage)
        block = self.blocking()
        ok_c, warn_c, bad_c = t["success"], t["warning"], t["danger"]
        L = s.common_length()
        comp = s.complete_videos()
        gaps = r.bridged_frames() if r is not None else []
        widths = s.measured_widths()
        closure = None if r is None or not np.isfinite(r.closure_gap_norm_px) else not r.closure_warning()
        items = [
            (L is not None, f"Synced slice: L = {L} frames" if L else "Start/end frames incomplete", bad_c, Stage.START),
            (len(comp) == len(s.videos), f"{len(comp)} of {len(s.videos)} videos fully labelled"
             + ("" if len(comp) == len(s.videos) else " (incomplete ones are left out)"),
             bad_c if not comp else warn_c, Stage.CLICK),
            (not gaps if comp else None, f"{len(gaps)} frame{'s' if len(gaps) != 1 else ''} not seen in any "
             f"{'video' if len(comp) == len(s.videos) else 'fully labelled video'} ({_ranges(gaps)}) — values are bridged"
             if gaps else "Every frame seen by at least one video", warn_c, Stage.CLICK),
            (s.orientation_complete(), _cap(s.orientation_text()) or "Image-right direction not labelled",
             bad_c, Stage.ORIENT),
            (s.scale.mm_per_px is not None,
             f"Scale {s.scale.mm_per_px:.4f} mm/px" if s.scale.mm_per_px else "No scale: px columns only",
             warn_c, Stage.SCALE),
            (closure, (f"Breath closes: open fit would end {self.closure_text(r, False)} from the start" if closure else
                       f"Loop closure gap {self.closure_text(r, False)} (over "
                       f"{f'{CLOSURE_WARN_MM:g} mm' if r and r.mm_per_px else f'{CLOSURE_WARN_PX:g} px'}): "
                       f"{self.closure_culprit(r)}") if closure is not None else "", warn_c, Stage.END),
            (bool(widths), f"Feature width measured in {len(widths)} of {len(s.videos)} videos" if widths else
             f"Feature width not measured — using default ({DEFAULT_FEATURE_WIDTH_MM:g} mm)", warn_c, Stage.WIDTH),
        ]
        one = self.single_axis_note()
        if one:
            items.insert(2, (False, one, warn_c, Stage.CLICK))
        items = [it for it in items if it[0] is not None]
        self.check_lbl.setText("<br>".join(
            f"<span style='color:{ok_c if ok else col}'>{'✓' if ok else ('✕' if col == bad_c else '!')}</span>"
            f"&nbsp; {txt if ok else self._a(st, txt)}" for ok, txt, col, st in items))
        self.export_btn.setEnabled(not block)
        self.copy_btn.setEnabled(not block)
        self.block_lbl.setText("Export blocked: " + "; ".join(f"{why} — {self._a(st, 'fix')}" for why, st in block)
                               if block else "")
        self.block_lbl.setVisible(bool(block))

    def single_axis_note(self) -> str:
        """'' unless every fused video lies on one probe axis (mod 180): then x/y perpendicular to it is not
        observed, only pulled toward that plane by the fit."""
        r, s = self.result, self.s
        if r is None or not r.used.any():
            return ""
        used = [i for i in range(len(s.videos)) if r.used[i]]
        if len({round(s.videos[i].angle_deg % 180, 6) for i in used}) > 1:
            return ""
        return (f"Only one probe angle ({self.ctrl.angle_label(used[0])}): motion perpendicular to its image "
                "plane is not measured")

    def closure_text(self, r: FusionResult, axes: bool = True) -> str:
        g = r.closure_gap_px
        mm = r.mm_per_px
        txt = f"{np.linalg.norm(g):.2f} px" + (f" ({np.linalg.norm(g) * mm:.2f} mm)" if mm else "")
        if axes:
            txt += " · x {:+.2f}, y {:+.2f}, z {:+.2f} px".format(*g)
        return txt

    def closure_culprit(self, r: FusionResult) -> str:
        """The video whose own last-frame click is farthest from its frame-0 click."""
        off = np.linalg.norm(r.last_offset_px, axis=1)
        if not np.isfinite(off).any():
            return "check the end frames"
        i = int(np.nanargmax(off))
        mm = f" = {off[i] * r.mm_per_px:.2f} mm" if r.mm_per_px else ""
        return f"largest last-frame offset {self.ctrl.angle_label(i)} ({off[i]:.1f} px{mm}); check the end frames"

    def _default_name(self) -> str:
        p = self.ctrl.path
        stem = p.name.replace(".session.json", "").replace(".json", "") if p else "trajectory"
        return stem + "_trajectory.csv"

    def _export_dialog(self) -> None:
        if not self.confirm_export():
            return
        start = str(Path.home() / self._default_name())
        f, _ = QFileDialog.getSaveFileName(self, "Export trajectory", start, "CSV (*.csv)")
        if f:
            self.export_to(f if f.lower().endswith(".csv") else f + ".csv")

    def export_caveats(self) -> list[str]:
        """What the user should know before exporting (B13)."""
        r, s = self.result, self.s
        if r is None:
            return []
        out = []
        excl = [s.videos[i].name for i in range(len(s.videos)) if not r.used[i]]
        if excl:
            used = [s.videos[i].name for i in range(len(s.videos)) if r.used[i]]
            out.append(f"Only {len(used)} of {len(s.videos)} videos are fused ({', '.join(used)}); "
                       f"left out as incomplete: {', '.join(excl)}.")
        one = self.single_axis_note()
        if one:
            out.append(one + ": x/y there come only from the fit's pull toward that plane.")
        gaps = r.bridged_frames()
        if gaps:
            out.append(f"{len(gaps)} frame{'s' if len(gaps) != 1 else ''} ({_ranges(gaps)}) are not seen in any fused "
                       "video: their values are bridged by the smoothing (n_views = 0 in the CSV).")
        return out

    def confirm_export(self) -> bool:
        cav = self.export_caveats()
        return not cav or widgets.confirm(self, "Export with caveats?", "\n\n".join(cav), "Export anyway",
                                          "Go back")

    def export_to(self, path: str) -> tuple[Path, Path] | None:
        if self.result is None or self.blocking():
            return None
        try:
            out = export(self.s, self.result, path)
        except OSError as e:
            QMessageBox.warning(self, "Export failed", str(e))
            return None
        self.export_lbl.setText(f"Saved {out[0]} and {out[1].name} (the JSON lists which videos were fused)")
        self.ctrl.message.emit(f"Exported {out[0].name}")
        return out

    def clipboard_text(self) -> str:
        r = self.result
        buf = io.StringIO()
        w = csv.writer(buf, delimiter="\t", lineterminator="\n")
        w.writerow(self.model.cols)
        for k in range(r.length):
            vals = [self.model.value(k, c) for c in range(len(self.model.cols))]
            w.writerow([str(int(vals[0])), f"{vals[1]:.6f}"] + ["" if not np.isfinite(v) else f"{v:.6g}" for v in vals[2:]])
        return buf.getvalue()

    def copy(self) -> None:
        if self.result is None or (self.export_caveats() and not self.confirm_export()):
            return
        QGuiApplication.clipboard().setText(self.clipboard_text())
        self.ctrl.message.emit(f"Copied {self.result.length} rows to the clipboard")
