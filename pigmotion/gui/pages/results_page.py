"""Stage 7: fused trajectory table, plots, residuals, CSV export and clipboard copy."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QTableView,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...export import csv_columns, export
from ...fusion import FusionResult, fuse_session
from ...session import Stage
from .. import theme, widgets
from ..plots import PathPlot, TracePlot
from ..widgets import button, card, label
from .base import Page

HEADER = {"frame": "frame", "t_s": "t (s)", "x_px": "x (px)", "y_px": "y (px)", "z_px": "z (px)",
          "x_mm": "x (mm)", "y_mm": "y (mm)", "z_mm": "z (mm)"}


class ResultModel(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.r: FusionResult | None = None
        self.cols: list[str] = []
        self.provisional = False     # +x not labelled: x/y signs are provisional (C7)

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
            return "Sign provisional until +x is labelled on the Orientation step"
        return None

    def value(self, row: int, col: int) -> float:
        r = self.r
        if col == 0:
            return float(r.frames[row])
        if col == 1:
            return float(r.t_s[row])
        if col < 5:
            return float(r.xyz_px[row, col - 2])
        return float(r.xyz_mm[row, col - 5])

    def data(self, ix, role=Qt.DisplayRole):
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role != Qt.DisplayRole:
            return None
        v = self.value(ix.row(), ix.column())
        if not np.isfinite(v):
            return "—"
        c = ix.column()
        if c == 0:
            return f"{int(v)}"
        nd = 2 if 1 < c < 5 else 3
        txt = f"{v:.{nd}f}"
        return txt[1:] if txt.startswith("-") and float(txt) == 0 else txt   # no "-0.00"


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
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignRight | Qt.AlignVCenter)
        left.addWidget(self.table, 1)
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
        pl.addWidget(label("Trajectory", "h2"))
        self.trace = TracePlot()
        self.trace.setMinimumHeight(110)
        pl.addWidget(self.trace, 3)
        prow = QHBoxLayout()
        self.xy = PathPlot("x", "y")
        self.xz = PathPlot("x", "z", b_down=True)
        self.yz = PathPlot("y", "z", b_down=True)
        for w in (self.xy, self.xz, self.yz):
            w.setMinimumHeight(110)
            prow.addWidget(w)
        pl.addLayout(prow, 3)
        right.addWidget(pc, 3)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        rc, rl = card("Residuals (pick noise, px)")
        self.res_lbl = label("", "small", wrap=True)
        rl.addWidget(self.res_lbl)
        self.res_table = QTableWidget(0, 3)
        self.res_table.setHorizontalHeaderLabels(["Video", "Lateral", "Depth"])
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
        self.refresh("enter")

    def blocking(self) -> list[tuple[str, Stage]]:
        s = self.s
        out = []
        if s.common_length() is None:
            out.append(("start/end frames incomplete", Stage.START))
        elif not s.complete_videos():
            out.append(("no video has every required frame clicked", Stage.CLICK))
        if s.x_positive is None:
            out.append(("+x direction not labelled", Stage.ORIENT))
        return out

    def _a(self, stage: Stage, text: str) -> str:
        return f"<a href='stage:{stage.value}' style='color:{theme.tokens()['accent']}'>{text}</a>"

    def refresh(self, tag: str) -> None:
        s = self.s
        t = theme.tokens()
        try:
            self.result = fuse_session(s) if s.common_length() else None
        except ValueError:
            self.result = None
        r = self.result
        prov = s.x_positive is None
        self.model.set_result(r, provisional=prov)
        self.banner.setText(f"<b>x/y sign provisional</b> — {self._a(Stage.ORIENT, 'label +x on Orientation')} "
                            "before trusting x and y (marked *)." if prov else "")
        self.banner.setVisible(prov)
        mm = r is not None and r.xyz_mm is not None
        star = "*" if prov else ""
        self.res_table.setRowCount(0)
        if r is not None:
            xyz = r.xyz_mm if mm else r.xyz_px
            unit = "mm" if mm else "px"
            x, y, z = xyz.T
            self.trace.set_data(r.frames, [(f"x{star}", x, "x"), (f"y{star}", y, "y"), ("z (+deeper)", z, "z")], unit,
                                message="" if np.isfinite(xyz).any() else "No complete videos yet")
            for w, a, b in ((self.xy, x, y), (self.xz, x, z), (self.yz, y, z)):
                ok = np.isfinite(a).any() and np.isfinite(b).any()
                w.set_data(a, b, unit, message="" if ok else "undetermined")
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
            self.res_lbl.setText(
                f"Overall lateral {f(r.overall_lateral_rms_px, nu >= 3)}"
                + ("" if nu >= 3 else " (needs ≥3 videos)")
                + f"  ·  depth {f(r.overall_depth_rms_px, nu >= 2)}" + ("" if nu >= 2 else " (needs ≥2 videos)"))
            self.res_table.setRowCount(nu)
            for row, i in enumerate(used):
                for c, txt in enumerate((self.ctrl.angle_label(i), f(r.lateral_rms_px[i], nu >= 3, False),
                                         f(r.depth_rms_px[i], nu >= 2, False))):
                    it = QTableWidgetItem(txt)
                    it.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                    self.res_table.setItem(row, c, it)
        else:
            self.summary_lbl.setText("")
            self.used_lbl.setText("")
            self.res_lbl.setText("")
            for w in (self.trace, self.xy, self.xz, self.yz):
                w.message = "No result yet"
                w.update()
        # checklist (items link to their stage)
        block = self.blocking()
        ok_c, warn_c, bad_c = t["success"], t["warning"], t["danger"]
        L = s.common_length()
        comp = s.complete_videos()
        items = [
            (L is not None, f"Synced slice: L = {L} frames" if L else "Start/end frames incomplete", bad_c, Stage.START),
            (len(comp) == len(s.videos), f"{len(comp)} of {len(s.videos)} videos fully clicked"
             + ("" if len(comp) == len(s.videos) else " (incomplete ones are left out)"),
             bad_c if not comp else warn_c, Stage.CLICK),
            (s.x_positive is not None, f"+x = image {s.x_positive}" if s.x_positive else "+x not labelled",
             bad_c, Stage.ORIENT),
            (s.scale.mm_per_px is not None,
             f"Scale {s.scale.mm_per_px:.4f} mm/px" if s.scale.mm_per_px else "No scale: px columns only",
             warn_c, Stage.SCALE),
        ]
        self.check_lbl.setText("<br>".join(
            f"<span style='color:{ok_c if ok else col}'>{'✓' if ok else ('✕' if col == bad_c else '!')}</span>"
            f"&nbsp; {txt if ok else self._a(st, txt)}" for ok, txt, col, st in items))
        self.export_btn.setEnabled(not block)
        self.copy_btn.setEnabled(not block)
        self.block_lbl.setText("Export blocked: " + "; ".join(f"{why} — {self._a(st, 'fix')}" for why, st in block)
                               if block else "")
        self.block_lbl.setVisible(bool(block))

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
        if not np.isfinite(r.xyz_px[:, :2]).any():
            out.append("x and y are undetermined (need ≥2 fused videos at different angles): their columns "
                       "will be empty.")
        elif not np.isfinite(r.xyz_px[:, 1]).any() or not np.isfinite(r.xyz_px[:, 0]).any():
            out.append("One of x / y is undetermined: that column will be empty.")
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
